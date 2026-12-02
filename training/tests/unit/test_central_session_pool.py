from __future__ import annotations

from datetime import datetime, timezone

import asyncio
import json
import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp.test_utils import make_mocked_request

from fireworks.training.sdk import (
    TITOError,
    TITOFailureTraceConfig,
    TITOParseError,
    TITOParsedAssistant,
    TITOSidecar,
    TrajectoryDriftPolicy,
)
from fireworks.training.sdk.sampling import SampledCompletion, SampledRequestResult
from training.examples.tito_centralized_local._session_pool import _SessionPool, _SidecarSlot
from training.examples.tito_centralized_local._central_trial import (
    _CentralTrial,
)
from training.examples.tito_centralized_local._uds_forwarder import _run as run_forwarder
from training.examples.harbor_rl.tito import trial as harbor_trial
from training.examples.harbor_rl.tito.rollout import materialize_harbor_trajectory
from training.utils.rl.async_rl.errors import RecoverableRolloutError
from training.utils.rl.rollout.tito import materialize_tito_trajectory


@pytest.fixture
def harbor_available() -> None:
    pytest.importorskip("harbor")


class _Renderer:
    renderer_id = "central-owner-test"

    def render_conversation_tokens(self, request):
        return [1, 2]

    def render_contract_id(self, request):
        return self.renderer_id

    def stop_sequences(self, request):
        return None

    def parse_assistant(self, request, completion_ids, completion_text, finish_reason):
        return TITOParsedAssistant(
            message={"role": "assistant", "content": "answer"}, output_kind="text"
        )


class _Sampler:
    model = "policy"

    def __init__(self, *, block: bool = False):
        self.prompts = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.block = block

    async def sample_with_prompt_tokens_result(self, prompt_token_ids, **kwargs):
        self.prompts.append(tuple(prompt_token_ids))
        self.entered.set()
        if self.block:
            await self.release.wait()
        return SampledRequestResult(
            completions=[
                SampledCompletion(
                    text="answer",
                    full_tokens=[*prompt_token_ids, 3],
                    prompt_len=len(prompt_token_ids),
                    completion_len=1,
                    finish_reason="stop",
                    inference_logprobs=[-0.25],
                    sampling_logprobs=[-0.5],
                )
            ],
            server_metrics=None,
            logical_request_id=kwargs["logical_request_id"],
            attempts=1,
            wall_seconds=0,
        )


def test_policy_rejection_does_not_clear_central_context_exhaustion(tmp_path):
    slot = _SidecarSlot(_sidecar(_Sampler(), tmp_path))
    slot.record_chat_outcome("first", "tito_context_overflow")
    slot.record_chat_outcome("first", "tito_request_not_allowed")
    slot.record_chat_outcome("other", None)
    assert slot.context_exhausted == {"first"}
    slot.record_chat_outcome("first", None)
    assert not slot.context_exhausted


@pytest.mark.asyncio
@pytest.mark.usefixtures("harbor_available")
async def test_central_trial_rejects_and_scrubs_a_recorded_upstream_credential(
    monkeypatch, tmp_path
):
    # lazy: these imports require the optional Harbor package.
    from harbor.models.trial.config import TaskConfig
    from harbor.trial.trial import Trial

    from training.examples.tito_centralized_local.run import _run_trial

    credential = "fixture-upstream-canary"
    socket_dir = tmp_path / "socket"
    socket_dir.mkdir()
    trials_dir = tmp_path / "trials"
    evidence_files = []

    async def create(config):
        async def run():
            trial_path = trials_dir / config.trial_name
            trial_path.mkdir(parents=True)
            evidence = trial_path / "fixture.log"
            evidence.write_text(credential)
            evidence_files.append(evidence)
            return None

        return SimpleNamespace(agent=Mock(), add_hook=Mock(), run=run)

    monkeypatch.setattr(Trial, "create", create)
    owner = SimpleNamespace(
        open=AsyncMock(return_value=SimpleNamespace(trajectory_id="id", api_key="fixture-trial")),
        socket_dir=lambda _: socket_dir,
        context_exhausted=lambda _: False,
        abandon_if_open=AsyncMock(),
    )
    setup = SimpleNamespace(api_key=credential, sample_kwargs={"max_seq_len": 64, "max_tokens": 8})
    with pytest.raises(RecoverableRolloutError) as error:
        await _run_trial(
            TaskConfig(path=tmp_path), owner, setup=setup, trials_dir=trials_dir,
            docker_overlay=tmp_path / "overlay.json", tool_timeout_seconds=10,
        )
    assert error.value.reason == "credential_exposure"
    evidence, = evidence_files
    assert credential not in evidence.read_text()
    owner.abandon_if_open.assert_awaited_once_with("id")


def _sidecar(sampler, trace_root):
    sidecar = TITOSidecar(
        sampler,
        renderer=_Renderer(),
        max_context_tokens=64,
        max_output_tokens=16,
        failure_trace_config=TITOFailureTraceConfig(root_dir=trace_root),
    )
    # Only the test adapter supplies a base URL without opening a listener.
    sidecar._base_url = "http://127.0.0.1"
    return sidecar


async def _chat(
    sidecar,
    endpoint,
    *,
    key=None,
    content="prompt",
    writer=None,
    stream=False,
    reading=None,
):
    headers = {"authorization": f"Bearer {endpoint.api_key}"}
    if key is not None:
        headers["idempotency-key"] = key
    if writer is None:
        writer = Mock(
            write_headers=AsyncMock(), write=AsyncMock(), write_eof=AsyncMock()
        )
    body = json.dumps(
        {
            "model": "policy",
            "messages": [{"role": "user", "content": content}],
            "stream": stream,
        }
    ).encode()
    chunks = iter((body, b""))

    async def read():
        if reading is not None:
            reading.set()
        return next(chunks, b"")

    request = make_mocked_request(
        "POST",
        f"/trajectories/{endpoint.trajectory_id}/v1/chat/completions",
        headers=headers,
        match_info={"trajectory_id": endpoint.trajectory_id},
        writer=writer,
        payload=Mock(readany=read),
    )
    # aiohttp gives each live HTTP request its own task.
    response = await asyncio.create_task(sidecar._handle_openai_chat(request))
    return response.status


@pytest.mark.asyncio
async def test_session_pool_uses_same_sdk_request_and_receipt_as_sidecar(tmp_path):
    sampler = _Sampler()
    sandbox = _sidecar(sampler, tmp_path / "sandbox-traces")

    async def start():
        return _SidecarSlot(_sidecar(sampler, tmp_path / "central-traces"))

    owner = _SessionPool(start, max_live_per_sidecar=128)
    try:
        sandbox_endpoint = await sandbox.create_trajectory_async(
            serving_affinity_key="branch"
        )
        first = await owner.open(serving_affinity_key="branch")
        second = await owner.open()
        centralized = owner.route(first.trajectory_id)
        assert owner.route(second.trajectory_id) is centralized

        for sidecar, endpoint in ((sandbox, sandbox_endpoint), (centralized, first)):
            status = await _chat(sidecar, endpoint, key="turn-1")
            assert status == 200
            status = await _chat(sidecar, endpoint, key="turn-1")
            assert status == 200
            status = await _chat(sidecar, endpoint, key="turn-1", content="changed")
            assert status == 409

        a = await sandbox.finish_trajectory(sandbox_endpoint.trajectory_id)
        b = await owner.seal(first.trajectory_id)
        assert (a.status, b.status) == ("completed", "completed")
        assert a.serving_affinity_key_hash == b.serving_affinity_key_hash
        assert sampler.prompts == [(1, 2), (1, 2)]
        a_turn, b_turn = a.segments[0].turns[0], b.segments[0].turns[0]
        assert a_turn.exact_prompt_ids == b_turn.exact_prompt_ids
        assert a_turn.exact_completion_ids == b_turn.exact_completion_ids
        assert a_turn.assistant.message == b_turn.assistant.message
        assert len(a.response_attempts) == len(b.response_attempts) == 2
        a_rollout = materialize_tito_trajectory(a, reward=0.25)
        b_rollout = materialize_tito_trajectory(b, reward=0.25)
        assert len(a_rollout.segments) == len(b_rollout.segments) == 1
        assert a_rollout.segments == b_rollout.segments
        assert a_rollout.segments[0].loss_mask == [0, 0, 1]
        assert a_rollout.segments[0].logprobs == [0.0, 0.0, -0.5]
        with pytest.raises(TITOError, match="unknown central TITO trajectory"):
            owner.route(first.trajectory_id)
    finally:
        await owner.close()
        await sandbox.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [1, 128])
async def test_owner_releases_slot_only_after_sdk_terminalizes(tmp_path, capacity):
    sampler = _Sampler(block=True)

    async def start():
        return _SidecarSlot(_sidecar(sampler, tmp_path / "central-traces"))

    owner = _SessionPool(start, max_live_per_sidecar=capacity)
    try:
        initial = await owner.open()
        sidecar = owner.route(initial.trajectory_id)
        in_flight = asyncio.create_task(_chat(sidecar, initial))
        await asyncio.wait_for(sampler.entered.wait(), timeout=2)
        siblings = [await owner.open() for _ in range(capacity - 1)]
        assert all(
            owner.route(sibling.trajectory_id) is sidecar for sibling in siblings
        )
        other = await owner.open()
        assert owner.route(other.trajectory_id) is not sidecar
        rejected = await owner.fail(initial.trajectory_id, "owner_test_failed")
        assert rejected.status == "failed"
        assert rejected.terminal_reason == "owner_test_failed"
        await asyncio.gather(in_flight, return_exceptions=True)
        assert in_flight.cancelled()
        if siblings:
            sampler.release.set()
            assert await _chat(sidecar, siblings[0]) == 200
            assert (await owner.seal(siblings[0].trajectory_id)).status == "completed"
        replacement = await owner.open()
        assert owner.route(replacement.trajectory_id) is sidecar
    finally:
        await owner.close()
    with pytest.raises(RuntimeError, match="closing"):
        await owner.open()


@pytest.mark.asyncio
async def test_close_drains_seal_waiting_on_transport(monkeypatch, tmp_path):
    sampler = _Sampler(block=True)
    sidecar = _sidecar(sampler, tmp_path / "central-traces")
    started = asyncio.Event()
    sdk_finish = sidecar.finish_trajectory

    async def start():
        return _SidecarSlot(sidecar)

    async def wait_for_transport(trajectory_id):
        started.set()
        return await sdk_finish(trajectory_id)

    monkeypatch.setattr(sidecar, "finish_trajectory", wait_for_transport)
    owner = _SessionPool(start, max_live_per_sidecar=1)
    endpoint = await owner.open()
    call = asyncio.create_task(_chat(sidecar, endpoint))
    await asyncio.wait_for(sampler.entered.wait(), timeout=2)
    seal = asyncio.create_task(owner.seal(endpoint.trajectory_id))
    await asyncio.wait_for(started.wait(), timeout=2)
    try:
        await asyncio.wait_for(owner.close(), timeout=2)
        await asyncio.gather(call, seal, return_exceptions=True)
        assert call.cancelled()
        assert seal.cancelled()
        engine = sidecar._engine_for(endpoint.trajectory_id)
        assert engine.is_terminal
        assert (engine._core._tombstone.status, engine._core._tombstone.reason) == (
            "abandoned",
            "sidecar_shutdown",
        )
    finally:
        sampler.release.set()
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("centralized", [False, True], ids=["sidecar", "centralized"])
@pytest.mark.parametrize(
    "drop_after", [0, 1, 3], ids=["first-frame", "mid-stream", "after-eof"]
)
async def test_same_key_replays_committed_sse_after_delivery_loss(
    tmp_path, centralized, drop_after
):
    sampler = _Sampler()
    sidecar = _sidecar(sampler, tmp_path / "traces")
    frames = []

    async def start():
        return _SidecarSlot(sidecar)

    async def write(frame):
        if len(frames) == drop_after:
            raise ConnectionResetError("fixture disconnect")
        frames.append(frame)

    dropped = Mock(
        write_headers=AsyncMock(),
        write=AsyncMock(side_effect=write),
        write_eof=AsyncMock(),
    )
    replay = Mock(write_headers=AsyncMock(), write=AsyncMock(), write_eof=AsyncMock())
    owner = _SessionPool(start, max_live_per_sidecar=128)
    try:
        endpoint = await (
            owner.open() if centralized else sidecar.create_trajectory_async()
        )
        sid = endpoint.trajectory_id
        handler = owner.route(sid) if centralized else sidecar
        assert (
            await _chat(handler, endpoint, key="first", writer=dropped, stream=True)
            == 200
        )
        assert len(frames) == drop_after
        assert dropped.write_eof.await_count == (drop_after == 3)
        # In the EOF case the artificial client discards the complete
        # response rather than turning server EOF into a delivery receipt.
        assert (
            await _chat(handler, endpoint, key="first", writer=replay, stream=True)
            == 200
        )
        repeated = [call.args[0] for call in replay.write.await_args_list]
        assert len(repeated) == 3 and repeated[-1] == b"data: [DONE]\n\n"
        assert frames == repeated[:drop_after]
        assert len(sampler.prompts) == 1
        artifact = await (
            owner.seal(sid) if centralized else sidecar.finish_trajectory(sid)
        )
        assert sum(len(segment.turns) for segment in artifact.segments) == 1
        expected_first = "completed" if drop_after == 3 else "ambiguous"
        assert [attempt.emission for attempt in artifact.response_attempts] == [
            expected_first,
            "completed",
        ]
        run = materialize_tito_trajectory(artifact, reward=0.25)
        assert sum(sum(segment.loss_mask) for segment in run.segments) == 1
    finally:
        if centralized:
            await owner.close()
        else:
            await sidecar.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("second_key", [None, "next"])
async def test_session_pool_does_not_deduplicate_independent_requests(
    tmp_path, second_key
):
    sampler = _Sampler()
    sidecar = _sidecar(sampler, tmp_path / "traces")

    async def start():
        return _SidecarSlot(sidecar)

    owner = _SessionPool(start, max_live_per_sidecar=128)
    try:
        endpoint = await owner.open()
        assert await _chat(sidecar, endpoint, key="first") == 200
        assert await _chat(sidecar, endpoint, key=second_key) == 200
        artifact = await owner.seal(endpoint.trajectory_id)
        assert len(sampler.prompts) == 2
        assert sum(len(segment.turns) for segment in artifact.segments) == 2
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_concurrent_same_key_replays_after_the_first_sdk_call_commits(tmp_path):
    sampler = _Sampler(block=True)
    sidecar = _sidecar(sampler, tmp_path / "traces")
    duplicate_reading = asyncio.Event()

    async def start():
        return _SidecarSlot(sidecar)

    owner = _SessionPool(start, max_live_per_sidecar=128)
    try:
        endpoint = await owner.open()
        first = asyncio.create_task(_chat(sidecar, endpoint, key="first"))
        await asyncio.wait_for(sampler.entered.wait(), timeout=2)
        duplicate = asyncio.create_task(
            _chat(sidecar, endpoint, key="first", reading=duplicate_reading)
        )
        await asyncio.wait_for(duplicate_reading.wait(), timeout=2)
        assert not duplicate.done()
        sampler.release.set()
        assert await asyncio.wait_for(asyncio.gather(first, duplicate), timeout=2) == [
            200,
            200,
        ]
        artifact = await owner.seal(endpoint.trajectory_id)
        assert len(sampler.prompts) == 1
        assert sum(len(segment.turns) for segment in artifact.segments) == 1
        assert len(artifact.response_attempts) == 2
    finally:
        sampler.release.set()
        await owner.close()


@pytest.mark.asyncio
async def test_shared_sidecar_keeps_scope_and_sdk_terminal_retention(
    tmp_path, monkeypatch
):
    from fireworks.training.sdk.tito import _sidecar as sdk_sidecar

    monkeypatch.setattr(sdk_sidecar, "_TERMINAL_ENGINE_LIMIT", 2)
    sampler = _Sampler()
    sidecar = _sidecar(sampler, tmp_path / "traces")

    async def start():
        return _SidecarSlot(sidecar)

    owner = _SessionPool(start, max_live_per_sidecar=128)
    try:
        first, other = await owner.open(), await owner.open()
        assert owner.route(first.trajectory_id) is owner.route(other.trajectory_id)
        wrong_credential = replace(first, api_key=other.api_key)
        assert await _chat(sidecar, wrong_credential) == 401
        assert not sampler.prompts

        assert await _chat(sidecar, first) == 200
        engine_ref = weakref.ref(sidecar._engine_for(first.trajectory_id))
        assert engine_ref() is not None
        await owner.seal(first.trajectory_id)
        assert engine_ref() is not None and engine_ref().is_terminal
        assert await _chat(sidecar, first) == 410
        for _ in range(2):
            endpoint = await owner.open()
            await owner.abandon(endpoint.trajectory_id, "test_eviction")
        assert len(sidecar._terminal_engines) == 2
        assert engine_ref() is None
        assert await _chat(sidecar, first) == 401
        assert len(sampler.prompts) == 1
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_session_pool_preserves_explicit_history_rejection(tmp_path):
    sampler = _Sampler()
    sidecar = _sidecar(sampler, tmp_path / "traces")

    async def start():
        return _SidecarSlot(sidecar)

    owner = _SessionPool(start, max_live_per_sidecar=128)
    try:
        endpoint = await owner.open(
            drift_policy=TrajectoryDriftPolicy(on_other_mismatch="reject")
        )
        assert await _chat(sidecar, endpoint, key="first") == 200
        assert await _chat(sidecar, endpoint, key="next", content="edited") == 409
        artifact = await owner.seal(endpoint.trajectory_id)
        assert len(sampler.prompts) == 1
        assert sum(len(segment.turns) for segment in artifact.segments) == 1
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "owner_verb,sdk_verb,args",
    [
        ("seal", "finish_trajectory", ()),
        ("abandon", "abandon_trajectory", ("fixture_cancel",)),
        ("fail", "fail_trajectory", ("fixture_error",)),
    ],
)
@pytest.mark.parametrize("retired", [False, True], ids=["still-live", "retired"])
async def test_sdk_terminalization_error_respects_actual_slot_state(
    monkeypatch, tmp_path, owner_verb, sdk_verb, args, retired
):
    sampler = _Sampler()

    async def start():
        return _SidecarSlot(_sidecar(sampler, tmp_path / "traces"))

    owner = _SessionPool(start, max_live_per_sidecar=1)
    try:
        endpoint = await owner.open()
        sid = endpoint.trajectory_id
        sidecar = owner.route(sid)
        finish = getattr(sidecar, sdk_verb)

        async def broken(trajectory_id, *reason):
            if retired:
                await finish(trajectory_id, *reason)
            raise RuntimeError("fixture terminalization error")

        monkeypatch.setattr(sidecar, sdk_verb, broken)
        with pytest.raises(RuntimeError, match="fixture terminalization error"):
            await getattr(owner, owner_verb)(sid, *args)
        replacement = await owner.open()
        if retired:
            with pytest.raises(TITOError, match="unknown central TITO trajectory"):
                owner.route(sid)
            assert owner.route(replacement.trajectory_id) is sidecar
        else:
            assert owner.route(sid) is sidecar
            assert owner.route(replacement.trajectory_id) is not sidecar
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("centralized", [False, True], ids=["sidecar", "centralized"])
async def test_retained_malformed_tool_action_remains_trainable(
    monkeypatch, tmp_path, centralized
):
    sampler = _Sampler()
    sidecar = _sidecar(sampler, tmp_path / "traces")

    async def start():
        return _SidecarSlot(sidecar)

    def reject_tool_call(*_args):
        raise TITOParseError("fixture malformed tool", reason_code="tool_unknown_name")

    owner = _SessionPool(start, max_live_per_sidecar=128)
    try:
        endpoint = await (
            owner.open() if centralized else sidecar.create_trajectory_async()
        )
        sid = endpoint.trajectory_id
        assert await _chat(sidecar, endpoint, key="first") == 200
        monkeypatch.setattr(sidecar._renderer, "parse_assistant", reject_tool_call)
        assert await _chat(sidecar, endpoint, key="next", content="second") == 422
        artifact = await (
            _CentralTrial(owner, endpoint).settle("failed", "NonZeroAgentExitCodeError")
            if centralized
            else sidecar.fail_trajectory(sid, "NonZeroAgentExitCodeError")
        )
        assert artifact.status == "failed"
        assert artifact.malformed_tool_call.reason_code == "tool_unknown_name"
        assert len(sampler.prompts) == 2
        assert len(artifact.response_attempts) == 1
        if not centralized:
            monkeypatch.setattr(harbor_trial, "_load_sidecar_artifact", lambda *args, **kwargs: (artifact, {}))
            outcome = harbor_trial._finish_harbor_trial(
                harbor_trial.HarborTrialOutcome(
                    task_name="task",
                    trial_name="trial",
                    trial_path=tmp_path,
                    reward=None,
                    rewards={},
                    exception_type="NonZeroAgentExitCodeError",
                    exception_message=None,
                ),
                raw_rewards={"partial": 0.8, "aux": float("nan")},
                reward_key="partial",
                terminal_failure_reward=None,
                retry_names=frozenset(),
                retryable_e2b_timeout=False,
                retryable_sidecar_readiness=False,
                isolated_artifacts=tmp_path,
            )
            assert outcome.reward == 0.0
            assert outcome.rewards == {"partial": 0.0}
            assert outcome.reward_source == "malformed_tool_call"
        rollout = materialize_tito_trajectory(artifact, reward=1.0)
        assert {segment.reward for segment in rollout.segments} == {0.0}
        assert rollout.segments[-1].loss_mask[-1] == 1
        assert rollout.segments[-1].logprobs[-1] == -0.5
    finally:
        if centralized:
            await owner.close()
        else:
            await sidecar.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["empty", "ambiguous", "complete"])
async def test_central_artifact_uses_shared_delivery_policy(
    tmp_path, delivery
) -> None:
    sidecar = _sidecar(_Sampler(), tmp_path / "traces")
    try:
        endpoint = await sidecar.create_trajectory_async()
        if delivery == "ambiguous":
            writer = Mock(
                write_headers=AsyncMock(),
                write=AsyncMock(side_effect=ConnectionResetError("fixture disconnect")),
                write_eof=AsyncMock(),
            )
            await _chat(sidecar, endpoint, writer=writer, stream=True)
        elif delivery == "complete":
            assert await _chat(sidecar, endpoint) == 200
        artifact = await sidecar.finish_trajectory(endpoint.trajectory_id)
        if delivery == "complete":
            run = materialize_tito_trajectory(artifact, reward=0.25)
            assert sum(sum(segment.loss_mask) for segment in run.segments) == 1
        else:
            outcome = SimpleNamespace(trajectory_artifact=artifact, reward=0.25)
            with pytest.raises(RecoverableRolloutError, match="no policy-visible"):
                materialize_harbor_trajectory(
                    outcome, max_context_tokens=128, debug_enabled=False
                )
    finally:
        await sidecar.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("primary", [asyncio.CancelledError, ValueError])
@pytest.mark.usefixtures("harbor_available")
async def test_pi_forwarder_cleanup_preserves_primary_error(primary):
    # lazy: the Pi agent requires the optional Harbor package.
    from training.examples.tito_centralized_local.agent import CentralizedPi

    agent = object.__new__(CentralizedPi)
    agent._policy_api_key = "fixture-bearer"
    agent._run_pi = AsyncMock(side_effect=primary("Pi ended"))
    agent._context_exhausted = lambda: False
    environment = SimpleNamespace(
        exec=AsyncMock(side_effect=FileNotFoundError("container gone"))
    )
    with pytest.raises(primary, match="Pi ended"):
        await agent._run_with_forwarder("fixture", environment)
    assert agent._central_status[0] == (
        "abandoned" if primary is asyncio.CancelledError else "failed"
    )
    assert agent._policy_api_key == ""
    environment.exec.assert_awaited_once()


@pytest.mark.asyncio
async def test_forwarder_cannot_report_ready_without_socket(tmp_path):
    ready = tmp_path / "forward.pid"
    with pytest.raises(FileNotFoundError):
        await run_forwarder(str(tmp_path / "missing.sock"), 18765, ready)
    assert not ready.exists()


@pytest.mark.asyncio
@pytest.mark.usefixtures("harbor_available")
async def test_running_pi_preserves_error_when_owner_closes(tmp_path):
    # lazy: the Pi agent requires the optional Harbor package.
    from training.examples.tito_centralized_local.agent import CentralizedPi

    async def start():
        return _SidecarSlot(_sidecar(_Sampler(), tmp_path / "traces"))

    owner = _SessionPool(start, max_live_per_sidecar=128)
    endpoint = await owner.open()
    trial = _CentralTrial(owner, endpoint)
    agent = object.__new__(CentralizedPi)
    agent._context_exhausted = trial.context_exhausted

    async def run(*_args):
        await owner.close()
        raise ValueError("primary Pi failure")

    agent._run_pi = run
    environment = SimpleNamespace(exec=AsyncMock())
    with pytest.raises(ValueError, match="primary Pi failure"):
        await agent._run_with_forwarder("fixture", environment)
    command = environment.exec.await_args.kwargs["command"]
    assert "fi; rm -f " in command and "models.json" in command
    assert agent._central_status == ("failed", "ValueError")
    await trial.abandon_if_open(None, None, None)
    assert not owner._active


@pytest.mark.asyncio
@pytest.mark.usefixtures("harbor_available")
async def test_pi_context_exhaustion_keeps_nonzero_terminal_disposition():
    # lazy: these imports require the optional Harbor package.
    from harbor.agents.installed.base import NonZeroAgentExitCodeError

    # lazy: the Pi agent requires the optional Harbor package.
    from training.examples.tito_centralized_local.agent import CentralizedPi

    agent = object.__new__(CentralizedPi)
    agent._context_exhausted = lambda: True
    agent._run_pi = AsyncMock()
    environment = SimpleNamespace(exec=AsyncMock())
    with pytest.raises(NonZeroAgentExitCodeError, match="context budget exhausted"):
        await agent._run_with_forwarder("fixture", environment)
    assert agent._central_status == ("failed", "context_budget_exhausted")


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        ('[environment]\ndocker_image = "example:fixture"\nnetwork_mode = "public"\n', "offline environment"),
        (
            '[environment]\ndocker_image = "example:fixture"\n[verifier]\nnetwork_mode = "allowlist"\n',
            "offline verifier",
        ),
        ('[environment]\ndocker_image = "example:fixture"\n[agent]\nnetwork_mode = "public"\n', "offline agent"),
        ('[environment]\ndocker_image = "example:fixture"\n[agent]\nallowed_hosts = ["example.org"]\n', "offline agent"),
        ('[verifier]\nenvironment_mode = "separate"\n', "network-disabled task container"),
        ("", "prepared Docker image"),
    ],
)
@pytest.mark.usefixtures("harbor_available")
def test_example_rejects_tasks_outside_its_isolation_contract(tmp_path, section, expected):
    # lazy: these imports require the optional Harbor package.
    from training.examples.tito_centralized_local.run import _local_task

    (tmp_path / "task.toml").write_text(section)
    with pytest.raises(ValueError, match=expected):
        _local_task(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rewards", "error", "malformed", "verifier_started", "lifecycle", "expected_reward", "expected_error"),
    [
        ({"reward": 1.0}, None, False, False, True, 1.0, None),
        ({"reward": float("nan")}, None, False, False, True, None, "RecoverableRolloutError"),
        ({"reward": float("inf")}, None, False, False, True, None, "RecoverableRolloutError"),
        ({"reward": -float("inf")}, None, False, False, True, None, "RecoverableRolloutError"),
        ({"reward": True}, None, False, False, True, None, "RecoverableRolloutError"),
        ({"reward": "invalid"}, None, False, False, True, None, "RecoverableRolloutError"),
        ({"reward": 1.0, "metric": float("nan")}, None, False, False, True, None, "RecoverableRolloutError"),
        ({"reward": float("nan")}, "VerifierTimeoutError", False, False, True, None, "VerifierTimeoutError"),
        ({"reward": 1.0}, None, True, False, True, 0.0, None),
        (None, "NonZeroAgentExitCodeError", True, False, True, 0.0, None),
        ({"reward": 1.0}, "AgentTimeoutError", True, False, True, 1.0, "AgentTimeoutError"),
        ({"reward": float("nan")}, None, True, False, True, 0.0, None),
        ({"reward": 1.0, "metric": float("nan")}, None, True, False, True, 0.0, None),
        ({"reward": 1.0}, None, False, False, False, 1.0, "RecoverableRolloutError"),
        (None, "NonZeroAgentExitCodeError", True, True, True, None, "RecoverableRolloutError"),
        (None, "VerifierTimeoutError", False, True, True, None, "VerifierTimeoutError"),
    ],
    ids=[
        "finite", "nan", "inf", "negative-inf", "boolean", "non-numeric",
        "bad-auxiliary-score", "bad-score-on-error", "malformed", "malformed-exit",
        "malformed-other-error", "malformed-ignores-score", "malformed-ignores-auxiliary-score",
        "missing-pi-lifecycle", "interrupted-verifier-after-malformed-call",
        "verifier-keeps-specific-timeout",
    ],
)
@pytest.mark.usefixtures("harbor_available")
async def test_example_seals_before_verifier(
    tmp_path, monkeypatch, rewards, error, malformed, verifier_started, lifecycle,
    expected_reward, expected_error,
):
    # lazy: these imports require the optional Harbor package.
    from harbor.trial.hooks import TrialEvent

    from training.examples.tito_centralized_local import run as example
    from training.examples.tito_centralized_local.agent import CentralizedPi

    sampler = _Sampler()
    sidecar = _sidecar(sampler, tmp_path / "traces")

    async def start():
        return _SidecarSlot(sidecar, tmp_path)

    def reject_tool_call(*_args):
        raise TITOParseError("fixture malformed tool", reason_code="tool_unknown_name")

    owner = _SessionPool(start, max_live_per_sidecar=1)
    setup = SimpleNamespace(
        api_key="synthetic-test-credential",
        sample_kwargs={"max_seq_len": 128, "max_tokens": 16},
    )
    (tmp_path / "task.toml").write_text('[environment]\ndocker_image = "example:fixture"\n')
    task = example._local_task(tmp_path)
    overlay = tmp_path / "network.json"

    class FixtureTrial:
        def __init__(self, config):
            self.config = config
            self.agent = object.__new__(CentralizedPi)

        def add_hook(self, event, callback):
            assert event == TrialEvent.AGENT_END
            self.finish_agent = callback

        async def run(self):
            endpoint = SimpleNamespace(
                trajectory_id=next(iter(owner._active)),
                api_key=self.agent._policy_api_key,
            )
            encoded = self.config.model_dump_json()
            assert setup.api_key not in encoded
            assert endpoint.api_key not in encoded
            assert self.config.environment.mounts[0]["read_only"]
            assert self.config.environment.extra_docker_compose == [overlay]
            assert await _chat(sidecar, endpoint, content="setup") == 200
            if malformed:
                monkeypatch.setattr(sidecar._renderer, "parse_assistant", reject_tool_call)
                assert await _chat(sidecar, endpoint, key="malformed", content="second") == 422
            self.agent._central_status = ("failed", error) if error or malformed else ("completed", None)
            if lifecycle:
                lifecycle_path = tmp_path / self.config.trial_name / "agent" / "pi.txt"
                lifecycle_path.parent.mkdir(parents=True)
                lifecycle_path.write_text("")
            await self.finish_agent(None)
            assert await _chat(sidecar, endpoint, content="later") == 410
            return SimpleNamespace(
                verifier_result=None if rewards is None else SimpleNamespace(rewards=rewards),
                verifier=SimpleNamespace(started_at=datetime.now(timezone.utc))
                if verifier_started else None,
                exception_info=None if error is None else SimpleNamespace(
                    exception_type=error, exception_message="fixture trial error"
                ),
            )

    async def create(config):
        return FixtureTrial(config)

    monkeypatch.setattr(example.Trial, "create", create)
    materialize = example._materialize_pi_trajectory

    def off_loop_materialize(*args, **kwargs):
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        return materialize(*args, **kwargs)

    monkeypatch.setattr(example, "_materialize_pi_trajectory", off_loop_materialize)
    try:
        outcome = await example._run_trial(
            task, owner, setup=setup, trials_dir=tmp_path,
            docker_overlay=overlay, tool_timeout_seconds=20,
        )
        assert outcome.reward == expected_reward
        assert outcome.exception_type == expected_error
        assert (outcome.rollout is not None) == (expected_error is None)
        assert len(sampler.prompts) == (2 if malformed else 1)
        if expected_reward is None:
            assert outcome.rewards == {}
        if verifier_started and error == "NonZeroAgentExitCodeError":
            assert outcome.exception_message == "Harbor verifier started but produced no result"
        elif verifier_started:
            assert outcome.exception_message == "fixture trial error"
        elif expected_error == "RecoverableRolloutError":
            if lifecycle:
                assert outcome.exception_message == "Harbor verifier rewards must be finite numbers"
            else:
                assert "Pi trial produced no lifecycle stream" in outcome.exception_message
        if malformed and not expected_error:
            assert outcome.reward_source == "malformed_tool_call"
            assert outcome.rewards == {"reward": 0.0}
            assert outcome.exception_message is None
            assert {segment.reward for segment in outcome.rollout.segments} == {0.0}
    finally:
        await owner.close()


@pytest.mark.usefixtures("harbor_available")
def test_centralized_task_reuses_docker_runtime_policy(tmp_path, monkeypatch) -> None:
    # lazy: these imports require the optional Harbor package.
    from training.examples.tito_centralized_local import run as centralized_run

    context = tmp_path / "environment"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM scratch\n")
    document = {"environment": {"network_mode": "no-network"}}
    monkeypatch.setattr(centralized_run, "_task_document", lambda task: document)
    monkeypatch.setattr(centralized_run, "_task_prebuilt_image", lambda task: "prepared:local")
    assert centralized_run._local_task(tmp_path).path == tmp_path

    document["environment"]["kwargs"] = {"custom_runtime": True}
    with pytest.raises(ValueError, match="runtime overrides"):
        centralized_run._local_task(tmp_path)
