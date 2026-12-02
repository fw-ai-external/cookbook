"""Real artifact-process values, failure recovery and input-file lifetime."""

from training.tests._replay_refs import replay_refs, replay_rows
import asyncio
import hashlib
import inspect
import json
import multiprocessing
import os
import time
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from pathlib import Path
from typing import Any, Callable

import pytest

from fireworks.training.sdk import (
    TITOChatRequest,
    TITOMetricSummary,
    TITOParsedAssistant,
    TITOResponseAttempt,
    TITOSegmentResult,
    TITOTrajectoryArtifact,
    TITOTurn,
)
from training.examples.harbor_rl.tito import _artifact_io
from training.examples.harbor_rl.tito._artifact_io import (
    ArtifactProcessPool,
    _ArtifactWorker,
)
from training.examples.harbor_rl.tito.rollout import materialize_harbor_trajectory
from training.examples.harbor_rl.tito.trial import (
    HarborTrialOutcome,
    _finish_harbor_trial,
)
from training.utils.rl.async_rl.errors import RecoverableRolloutError


@pytest.fixture
def pool():
    worker = _ArtifactWorker()
    yield worker
    asyncio.run(worker.aclose())


def _wait_for_release(started: Path, release: Path, finished: Path) -> int:
    started.write_text(str(os.getpid()))
    deadline = time.monotonic() + 15
    while not release.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("test did not release worker")
        time.sleep(0.005)
    finished.write_text("finished")
    return os.getpid()


def _crash_after_signal(started: Path) -> None:
    started.touch()
    time.sleep(0.1)
    os._exit(23)


def _crash_once(marker: Path) -> int:
    if not marker.exists():
        marker.write_text(str(os.getpid()))
        os._exit(23)
    return os.getpid()


def test_cancellation_drains_inputs_and_close_reaps_worker(pool, tmp_path):
    async def check():
        started, release, finished = (
            tmp_path / name for name in ("start", "release", "end")
        )
        task = asyncio.create_task(
            pool.run(_wait_for_release, started, release, finished)
        )
        try:
            async with asyncio.timeout(20):
                while not started.exists():
                    await asyncio.sleep(0.01)
            pid = int(started.read_text())
            assert pid != os.getpid()
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0.02)
                assert not task.done() and not finished.exists()
            release.touch()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert finished.exists()
            assert await pool.run(os.getpid) == pid
            await pool.aclose()
            assert pid not in {child.pid for child in multiprocessing.active_children()}
            with pytest.raises(RuntimeError, match="closed"):
                await pool.run(os.getpid)
        finally:
            release.touch()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


def test_worker_crash_does_not_poison_next_trial(pool):
    original_pid = asyncio.run(pool.run(os.getpid))
    with pytest.raises(BrokenProcessPool):
        asyncio.run(pool.run(os._exit, 23))
    assert asyncio.run(pool.run(os.getpid)) != original_pid


def test_transient_worker_crash_retries_current_trial(pool, tmp_path):
    worker_pid = asyncio.run(pool.run(_crash_once, tmp_path / "crashed"))
    assert worker_pid != os.getpid()


def test_worker_crash_does_not_fail_queued_trials(pool, tmp_path):
    async def check():
        # Keep cold worker import time outside the crash handshake timeout.
        await pool.run(os.getpid)
        started = tmp_path / "started"
        crash = asyncio.create_task(pool.run(_crash_after_signal, started))
        async with asyncio.timeout(10):
            while not started.exists():
                await asyncio.sleep(0.01)
        queued = [asyncio.create_task(pool.run(os.getpid)) for _ in range(3)]

        with pytest.raises(BrokenProcessPool):
            await crash
        pids = await asyncio.gather(*queued)
        assert len(set(pids)) == 1

    asyncio.run(check())


def test_default_artifact_worker_recycle_interval() -> None:
    interval = inspect.signature(ArtifactProcessPool).parameters["max_tasks_per_worker"]
    assert interval.default == 256


def test_worker_is_recycled_before_unbounded_artifact_growth():
    async def check():
        worker = ArtifactProcessPool(max_tasks_per_worker=2)
        try:
            first = await worker.run(os.getpid)
            second = await worker.run(os.getpid)
            third = await worker.run(os.getpid)
            assert first == second
            assert third != second
        finally:
            await worker.aclose()

    asyncio.run(check())


async def _read_worker_pid(path: Path) -> int:
    async with asyncio.timeout(20):
        while not path.exists() or not (value := path.read_text()):
            await asyncio.sleep(0.01)
    return int(value)


def test_pool_worker_crash_is_isolated_from_running_conversion(tmp_path: Path) -> None:
    async def check() -> None:
        pool = ArtifactProcessPool()
        started, release, finished = (tmp_path / name for name in ("start", "release", "end"))
        task = asyncio.create_task(pool.run(_wait_for_release, started, release, finished))
        try:
            original_pid = await _read_worker_pid(started)
            crashed = tmp_path / "crashed"
            recovered_pid = await pool.run(_crash_once, crashed)
            assert recovered_pid not in {original_pid, int(crashed.read_text())}
            assert await pool.run(os.getpid) == recovered_pid
            assert not task.done() and not finished.exists()
            release.touch()
            assert await task == original_pid
            assert finished.exists()
        finally:
            release.touch()
            await asyncio.gather(task, return_exceptions=True)
            await pool.aclose()
        assert not {original_pid, recovered_pid} & {child.pid for child in multiprocessing.active_children()}

    asyncio.run(check())


def test_pool_cancels_waiting_work_and_drains_workers_on_close(tmp_path: Path) -> None:
    async def check() -> None:
        pool = ArtifactProcessPool()
        release = tmp_path / "release"
        starts = [tmp_path / f"started-{i}" for i in range(2)]
        finishes = [tmp_path / f"finished-{i}" for i in range(2)]
        running = [
            asyncio.create_task(pool.run(_wait_for_release, started, release, finished))
            for started, finished in zip(starts, finishes)
        ]
        try:
            pids = await asyncio.gather(*(_read_worker_pid(path) for path in starts))
            assert len(set(pids)) == 2
            dropped = tmp_path / "dropped"
            cancelled = asyncio.create_task(pool.run(dropped.touch))
            queued = asyncio.create_task(pool.run(os.getpid))
            await asyncio.sleep(0)
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            closing = asyncio.gather(pool.aclose(), pool.aclose())
            await asyncio.sleep(0)
            assert not queued.done() and not closing.done()
            with pytest.raises(RuntimeError, match="artifact process pool is closed"):
                await pool.run(os.getpid)
            release.touch()
            assert await asyncio.gather(*running) == pids
            with pytest.raises(RuntimeError, match="artifact process pool is closed"):
                await queued
            await closing
            assert not dropped.exists()
            assert all(path.exists() for path in finishes)
        finally:
            release.touch()
            await asyncio.gather(*running, return_exceptions=True)
            await pool.aclose()
        assert not set(pids) & {child.pid for child in multiprocessing.active_children()}

    asyncio.run(check())


def test_pool_running_cancellation_releases_only_its_worker(tmp_path: Path) -> None:
    async def check() -> None:
        pool = ArtifactProcessPool()
        first = tmp_path / "first"
        second = tmp_path / "second"
        first.mkdir()
        second.mkdir()
        release = tmp_path / "release"
        cancelled = asyncio.create_task(
            pool.run(_wait_for_release, first / "start", release, first / "end")
        )
        other = asyncio.create_task(
            pool.run(_wait_for_release, second / "start", second / "release", second / "end")
        )
        try:
            first_pid, second_pid = await asyncio.gather(
                _read_worker_pid(first / "start"), _read_worker_pid(second / "start")
            )
            assert first_pid != second_pid
            cancelled.cancel()
            (second / "release").touch()
            assert await other == second_pid
            assert not cancelled.done() and not (first / "end").exists()
            assert await pool.run(os.getpid) == second_pid
            release.touch()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            assert (first / "end").exists()

            next_start = first / "next-start"
            next_release = first / "next-release"
            second_job = asyncio.create_task(
                pool.run(_wait_for_release, next_start, next_release, first / "next-end")
            )
            try:
                busy_pid = await _read_worker_pid(next_start)
                idle_pid = await pool.run(os.getpid)
                assert {busy_pid, idle_pid} == {first_pid, second_pid}
            finally:
                next_release.touch()
                await second_job
        finally:
            release.touch()
            (second / "release").touch()
            await asyncio.gather(cancelled, other, return_exceptions=True)
            await pool.aclose()
        assert not {first_pid, second_pid} & {child.pid for child in multiprocessing.active_children()}

    asyncio.run(check())


def test_pool_cancel_after_permit_handoff_does_not_lose_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    class InProcessWorker:
        def __init__(self, *, max_tasks_per_worker: int) -> None:
            pass

        async def run(self, function: Callable[..., Any], *args: Any) -> Any:
            return await function(*args)

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(_artifact_io, "_ArtifactWorker", InProcessWorker)

    async def check() -> None:
        pool = ArtifactProcessPool()
        loop = asyncio.get_running_loop()
        for _ in range(50):
            first_release, second_release = asyncio.Event(), asyncio.Event()
            first = asyncio.create_task(pool.run(first_release.wait))
            second = asyncio.create_task(pool.run(second_release.wait))
            cancelled_release = asyncio.Event()
            cancelled = asyncio.create_task(pool.run(cancelled_release.wait))
            next_release = asyncio.Event()
            queued = asyncio.create_task(pool.run(next_release.wait))
            await asyncio.sleep(0)

            first_release.set()
            # The returning task hands off the reserved permit before cancel()
            # runs. The cancelled waiter has not resumed to take a worker.
            loop.call_soon(cancelled.cancel)
            next_release.set()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            async with asyncio.timeout(2):
                assert await queued
            second_release.set()
            await asyncio.gather(first, second)
        await pool.aclose()

    asyncio.run(check())


def test_reward_only_evaluation_does_not_require_tito_artifact(tmp_path):
    outcome = HarborTrialOutcome(
        task_name="eval-task",
        trial_name="eval-trial",
        trial_path=tmp_path / "missing-artifacts",
        reward=None,
        rewards={},
        exception_type=None,
        exception_message=None,
        environment_type="e2b",
    )

    result = _finish_harbor_trial(
        outcome,
        raw_rewards={"reward": 0.75},
        reward_key="reward",
        terminal_failure_reward=0.0,
        retry_names=frozenset(),
        retryable_e2b_timeout=False,
        retryable_sidecar_readiness=False,
        require_trajectory_artifact=False,
    )

    assert result.reward == 0.75
    assert result.trajectory_artifact is None


def _write_artifact(root: Path, *, routing: bool) -> HarborTrialOutcome:
    turn = TITOTurn(
        turn_id="one",
        request=TITOChatRequest(messages=({"role": "user", "content": "q"},)),
        assistant=TITOParsedAssistant(
            message={"role": "assistant", "content": "answer"}
        ),
        exact_prompt_ids=(1, 2),
        exact_completion_ids=(3, 4),
        inference_logprobs=(-0.1, -0.3),
        sampling_logprobs=(-0.2, -0.4),
        routing_matrices=replay_refs(("route-3", "route-4")) if routing else None,
        response_id="response-one",
        finish_reason="stop",
        prompt_disposition="new_segment",
        prefix_match_tokens=None,
        realign_from_token=None,
        realigned_masked_tokens=0,
        requested_output_tokens=8,
        effective_output_tokens=8,
        context_remaining_tokens=100,
        server_metrics=None,
        sampler_wall_seconds=0.1,
        logical_request_id="logical-one",
        upstream_response_id="upstream-one",
        upstream_attempts=1,
    )
    artifact = TITOTrajectoryArtifact(
        lineage_mode="tree",
        trajectory_id="trajectory",
        serving_affinity_key_hash="hash",
        metadata={"nested": {"value": [1, "text"]}},
        status="completed",
        terminal_reason=None,
        segments=(
            TITOSegmentResult("segment", "initial", "contract", (turn,), "done"),
        ),
        calls=(),
        response_attempts=(TITOResponseAttempt("attempt", "one", "completed", 2.0),),
        metrics=TITOMetricSummary(counters={}, distributions={}),
        started_at=1.0,
        finished_at=2.0,
    )
    encoded = artifact.pack()
    directory = root / "artifacts/tito/compact"
    directory.mkdir(parents=True)
    (directory / "trajectory.tito").write_bytes(encoded)
    (directory / "trajectory.json").write_text(
        json.dumps(
            dict(
                schema_version=1,
                trajectory_id=artifact.trajectory_id,
                status=artifact.status,
                terminal_reason=artifact.terminal_reason,
                bytes=len(encoded),
                sha256=hashlib.sha256(encoded).hexdigest(),
            )
        )
    )
    (directory / "COMPLETE").write_bytes(b"complete\n")
    return HarborTrialOutcome("task", "trial", root, None, {}, None, None)


def _completion_options(**overrides):
    return (
        dict(
            raw_rewards={"reward": 0.0, "partial": 0.75},
            reward_key="partial",
            terminal_failure_reward=None,
            retry_names=frozenset(),
            retryable_e2b_timeout=False,
            retryable_sidecar_readiness=False,
        )
        | overrides
    )


@pytest.mark.parametrize("routing,debug", [(False, False), (True, True)])
def test_process_returns_exact_rollout_values(pool, tmp_path, routing, debug):
    outcome = _write_artifact(tmp_path, routing=routing)
    result = asyncio.run(
        pool.run(
            _finish_harbor_trial,
            outcome,
            isolated_artifacts=tmp_path / "artifacts/tito/compact",
            materializer=partial(
                materialize_harbor_trajectory,
                max_context_tokens=4096,
                debug_enabled=debug,
            ),
            **_completion_options(),
        )
    )
    assert (result.task_name, result.trial_name) == ("task", "trial")
    assert result.rewards == {"reward": 0.0, "partial": 0.75}
    assert result.trajectory_artifact is None
    (segment,) = result.rollout.segments
    assert segment.tokens == [1, 2, 3, 4]
    assert segment.logprobs == [0.0, 0.0, -0.2, -0.4]
    assert segment.raw_logprobs == [0.0, 0.0, -0.1, -0.3]
    assert segment.loss_mask == [0, 0, 1, 1]
    assert segment.reward == result.reward == 0.75
    assert replay_rows(segment.routing_matrices) == (["", "route-3", "route-4"] if routing else None)


def test_artifact_failures_leave_worker_usable(pool, tmp_path):
    outcome = _write_artifact(tmp_path, routing=False)
    convert = partial(
        pool.run,
        _finish_harbor_trial,
        outcome,
        isolated_artifacts=tmp_path / "artifacts/tito/compact",
        materializer=partial(
            materialize_harbor_trajectory, max_context_tokens=4096, debug_enabled=False
        ),
    )
    for overrides, message in [
        ({"raw_rewards": {"partial": float("nan")}}, "must be finite numbers"),
        ({"raw_rewards": {"partial": True}}, "must be finite numbers"),
        ({"raw_rewards": {"partial": 0.75, "aux": float("inf")}}, "must be finite numbers"),
        ({"raw_rewards": {"partial": 10**400}}, "must be finite numbers"),
        ({"raw_rewards": {}}, "did not produce a usable reward"),
        ({"retryable_e2b_timeout": True}, "command stream did not open"),
    ]:
        with pytest.raises(RecoverableRolloutError, match=message):
            asyncio.run(convert(**_completion_options(**overrides)))
    manifest_path = tmp_path / "artifacts/tito/compact/trajectory.json"
    manifest = manifest_path.read_text()
    invalid = json.loads(manifest)
    invalid["trajectory_id"] = "another-trial"
    manifest_path.write_text(json.dumps(invalid))
    with pytest.raises(RecoverableRolloutError, match="identity mismatch"):
        asyncio.run(convert(**_completion_options()))
    manifest_path.write_text(manifest)
    assert (
        asyncio.run(convert(**_completion_options())).rollout.segments[0].reward == 0.75
    )


@pytest.mark.parametrize("fault", ["missing_complete", "bit_flip", "last_byte"])
def test_invalid_artifact_never_reaches_the_materializer(tmp_path, fault):
    outcome = _write_artifact(tmp_path, routing=False)
    root = outcome.trial_path / "artifacts/tito/compact"
    if fault == "missing_complete":
        (root / "COMPLETE").unlink()
    else:
        artifact = root / "trajectory.tito"
        data = artifact.read_bytes()
        if fault == "bit_flip":
            middle = len(data) // 2
            data = data[:middle] + bytes([data[middle] ^ 1]) + data[middle + 1 :]
        else:
            data = data[:-1]
        artifact.write_bytes(data)
    with pytest.raises(RecoverableRolloutError):
        _finish_harbor_trial(
            outcome,
            isolated_artifacts=tmp_path / "artifacts/tito/compact",
            materializer=lambda _: pytest.fail("unverified data reached the materializer"),
            **_completion_options(),
        )


def test_setup_timeout_preserves_retry_policy(tmp_path):
    outcome = HarborTrialOutcome(
        "task", "trial", tmp_path, None, {}, "AgentSetupTimeoutError", "setup timed out"
    )
    with pytest.raises(RecoverableRolloutError):
        _finish_harbor_trial(
            outcome,
            isolated_artifacts=tmp_path / "artifacts/tito/compact",
            materializer=lambda _: pytest.fail(
                "setup failure must not be materialized"
            ),
            **_completion_options(
                raw_rewards=None,
                retry_names=frozenset({"AgentSetupTimeoutError"}),
            ),
        )


def test_pi_process_reconciles_lifecycle_and_timeout_metadata(pool, tmp_path):
    from training.examples.harbor_rl.harnesses.pi.rollout import _materialize_pi_trajectory

    outcome = _write_artifact(tmp_path, routing=True)
    convert = partial(
        pool.run,
        _finish_harbor_trial,
        outcome,
        isolated_artifacts=tmp_path / "artifacts/tito/compact",
        materializer=partial(
            _materialize_pi_trajectory, max_context_tokens=4096, debug_enabled=False
        ),
        **_completion_options(),
    )
    lifecycle = tmp_path / "agent" / "pi.txt"
    lifecycle.parent.mkdir()
    with pytest.raises(RecoverableRolloutError, match="no lifecycle stream"):
        asyncio.run(convert())
    lifecycle.write_text(
        json.dumps(dict(type="compaction_end", reason="overflow", willRetry=True))
    )
    with pytest.raises(RecoverableRolloutError, match="could not be reconciled"):
        asyncio.run(convert())
    lifecycle.write_text(
        json.dumps(
            dict(
                type="tool_execution_end",
                toolName="bash",
                toolCallId="call-one",
                result="timed out after 900 seconds",
            )
        )
    )
    result = asyncio.run(convert())
    assert result.rollout.metadata["pi_abandoned_turn_count"] == 0
    assert result.rollout.metadata["harness_tool_timeout_count"] == 1
    assert replay_rows(result.rollout.segments[0].routing_matrices) == ["", "route-3", "route-4"]


def test_drain_bound_discards_a_wedged_worker(pool, tmp_path, monkeypatch):
    """A worker that outlives the drain bound must not own the pool's process."""

    from training.examples.harbor_rl.tito import _artifact_io

    monkeypatch.setattr(_artifact_io, "_DRAIN_TIMEOUT_SECONDS", 1.0)
    started, release, finished = (
        tmp_path / name for name in ("start", "release", "end")
    )

    async def check():
        task = asyncio.create_task(
            pool.run(_wait_for_release, started, release, finished)
        )
        async with asyncio.timeout(20):
            while not started.exists():
                await asyncio.sleep(0.01)
        wedged_pid = int(started.read_text())
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The wedged worker is still running: the pool must have dropped it.
        assert not finished.exists()
        assert pool._executor is None  # noqa: SLF001
        async with asyncio.timeout(60):
            assert await pool.run(os.getpid) != wedged_pid

    try:
        asyncio.run(check())
    finally:
        release.touch()
