"""Run prepared local Pi tasks against one runner-owned TITO service."""

from __future__ import annotations

import asyncio
import json
import math
import tempfile
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from harbor.constants import MAIN_SERVICE_NAME
from harbor.models.trial.config import (
    AgentConfig,
    EnvironmentConfig,
    EnvironmentType,
    TaskConfig,
    TrialConfig,
)
from harbor.trial.hooks import TrialEvent, TrialHookEvent
from harbor.trial.trial import Trial

from training.examples.harbor_rl.harnesses.pi.constants import PINNED_PI_VERSION
from training.examples.harbor_rl.harnesses.pi.rollout import _materialize_pi_trajectory
from training.examples.harbor_rl.sandboxes.docker.compose_policy import has_local_dockerfile
from training.examples.harbor_rl.sandboxes.docker.tito import validate_docker_tito_task
from training.examples.harbor_rl.tito._runtime_config import resolve_max_context_tokens
from training.examples.harbor_rl.tito.trial import (
    HarborTrialOutcome,
    _redact_trial_artifacts,
    _task_document,
    _task_prebuilt_image,
    _trial_phase_timings,
)

from training.utils.rl.async_rl.errors import (
    DiscardTrajectoryError,
    RecoverableRolloutError,
)
from training.utils.termination import run_in_thread

from ._session_pool import _SessionPool
from ._central_trial import _CentralTrial
from .agent import CentralizedPi

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fireworks.training.sdk import TITOTrajectoryArtifact

    from training.utils.rl.rollout.setup import RolloutSetup


def _local_task(path: Path) -> TaskConfig:
    task = TaskConfig(path=path.resolve())
    document = _task_document(task)
    environment = path / "environment"
    has_compose = any(
        (environment / name).is_file()
        for name in ("docker-compose.yaml", "docker-compose.yml")
    )
    if document is None or document.get("steps") or has_compose:
        raise ValueError(
            "centralized TITO requires a local single-step task without Compose services"
        )
    verifier = document.get("verifier", {})
    if (
        verifier.get("environment") is not None
        or verifier.get("environment_mode") == "separate"
    ):
        # Harbor removes the agent Compose override for a separate verifier.
        raise ValueError(
            "centralized TITO requires verification in the network-disabled task container"
        )
    image = _task_prebuilt_image(task)
    if image is None:
        raise ValueError("centralized TITO requires a prepared Docker image")
    validate_docker_tito_task(
        document, {}, prebuilt_image=image, has_dockerfile=has_local_dockerfile(environment)
    )
    return task


async def _run_trial(
    task: TaskConfig,
    pool: _SessionPool,
    *,
    setup: RolloutSetup,
    trials_dir: Path,
    docker_overlay: Path,
    tool_timeout_seconds: int,
) -> HarborTrialOutcome:
    async with AsyncExitStack() as scope:
        endpoint = await pool.open(
            metadata={"harness": "pi", "task_name": task.path.name}
        )
        session = _CentralTrial(pool, endpoint)
        scope.push_async_exit(session.abandon_if_open)
        config = TrialConfig(
            task=task,
            trials_dir=trials_dir,
            agent=AgentConfig(
                import_path=f"{CentralizedPi.__module__}:{CentralizedPi.__name__}",
                kwargs={
                    "version": PINNED_PI_VERSION,
                    "context_limit": resolve_max_context_tokens(setup),
                    "output_limit": int(setup.sample_kwargs["max_tokens"]),
                    "tool_timeout_seconds": tool_timeout_seconds,
                },
            ),
            environment=EnvironmentConfig(
                type=EnvironmentType.DOCKER,
                mounts=[session.mount()],
                extra_docker_compose=[docker_overlay],
            ),
        )
        trial = await Trial.create(config)
        trial.agent._bind_centralized_policy(
            endpoint, context_exhausted=session.context_exhausted
        )
        artifact: TITOTrajectoryArtifact | None = None

        async def finalize_agent(_: TrialHookEvent) -> None:
            nonlocal artifact
            artifact = await session.settle(*trial.agent._central_status)

        trial.add_hook(TrialEvent.AGENT_END, finalize_agent)
        trial_path = trials_dir / config.trial_name
        try:
            result = await trial.run()
        finally:
            credential_exposed = await asyncio.to_thread(
                _redact_trial_artifacts,
                trial_path,
                endpoint.api_key,
                setup.api_key,
                reject=setup.api_key,
            )
        if credential_exposed:
            raise RecoverableRolloutError(
                "Central Harbor TITO recorded an upstream credential in trial artifacts",
                reason="credential_exposure",
            )
        rewards = (
            (result.verifier_result.rewards or {})
            if result.verifier_result is not None
            else {}
        )
        verifier_started_without_result = (
            result.verifier_result is None
            and getattr(getattr(result, "verifier", None), "started_at", None) is not None
        )
        error = result.exception_info
        exception_type = error.exception_type if error is not None else None
        malformed_tool_call = (
            not verifier_started_without_result
            and artifact is not None
            and artifact.malformed_tool_call is not None
            and exception_type in {None, "NonZeroAgentExitCodeError"}
        )
        if malformed_tool_call:
            rewards = {"reward": 0.0}
            error = None
            exception_type = None
        try:
            invalid_rewards = any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in rewards.values()
            )
        except OverflowError:
            invalid_rewards = True
        if invalid_rewards:
            rewards = {}
        outcome = HarborTrialOutcome(
            task_name=task.path.name,
            trial_name=config.trial_name,
            trial_path=trial_path,
            reward=rewards.get("reward"),
            rewards=rewards,
            exception_type=exception_type,
            exception_message=error.exception_message if error is not None else None,
            trajectory_artifact=artifact,
            phase_timings=_trial_phase_timings(result),
            reward_source="malformed_tool_call" if malformed_tool_call else None,
        )
        if verifier_started_without_result and exception_type in {None, "NonZeroAgentExitCodeError"}:
            return replace(
                outcome,
                exception_type="RecoverableRolloutError",
                exception_message="Harbor verifier started but produced no result",
            )
        if error is not None:
            return outcome
        if invalid_rewards:
            return replace(
                outcome,
                exception_type="RecoverableRolloutError",
                exception_message="Harbor verifier rewards must be finite numbers",
            )
        try:
            rollout = await run_in_thread(
                _materialize_pi_trajectory,
                outcome,
                max_context_tokens=resolve_max_context_tokens(setup),
                debug_enabled=False,
            )
        except (RecoverableRolloutError, DiscardTrajectoryError) as exc:
            return replace(outcome, exception_type=type(exc).__name__)
        return replace(outcome, rollout=rollout)


async def run_local_trials(
    setup: RolloutSetup,
    tasks: Sequence[Path],
    *,
    renderer_name: str,
    trials_dir: Path,
    concurrency: int = 1,
    tool_timeout_seconds: int = 120,
) -> list[HarborTrialOutcome]:
    """Run prebuilt single-step Pi tasks with network-disabled agent containers."""

    if concurrency < 1 or tool_timeout_seconds < 1:
        raise ValueError("concurrency and tool_timeout_seconds must be positive")
    if not tasks:
        return []
    resolved_tasks = [_local_task(path) for path in tasks]
    trials_dir = trials_dir.expanduser().resolve()
    pool = _SessionPool.for_harbor(
        setup, renderer_name, trials_dir / "tito-centralized"
    )
    slots = asyncio.Semaphore(concurrency)
    # The agent talks to a loopback-to-Unix forwarder. Attach no network,
    # including after agent execution when the verifier may run modified code.

    try:
        with tempfile.TemporaryDirectory(prefix="tito-central-network-") as overlay_dir:
            overlay = Path(overlay_dir) / "network.json"
            overlay.write_text(
                json.dumps({"services": {MAIN_SERVICE_NAME: {"network_mode": "none"}}}),
                encoding="utf-8",
            )

            async def run(task: TaskConfig) -> HarborTrialOutcome:
                async with slots:
                    return await _run_trial(
                        task,
                        pool,
                        setup=setup,
                        trials_dir=trials_dir,
                        docker_overlay=overlay,
                        tool_timeout_seconds=tool_timeout_seconds,
                    )

            async with asyncio.TaskGroup() as group:
                pending = [group.create_task(run(task)) for task in resolved_tasks]
            return [future.result() for future in pending]
    finally:
        await pool.close()
