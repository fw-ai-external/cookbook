"""Keep each centralized rollout on one SDK sidecar for its lifetime."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fireworks.training.sdk import (
    DeploymentSampler,
    TITOError,
    TITOFailureTraceConfig,
    TITOSidecar,
    TITOTrajectoryArtifact,
    TITOTrajectoryEndpoint,
    TrajectoryDriftPolicy,
)
from training.examples.harbor_rl.tito._ingress import (
    HarborTITOSidecar,
    require_harbor_request_policy,
)
from training.examples.harbor_rl.tito._runtime_config import (
    build_engine_options,
    resolve_max_context_tokens,
    sampling_defaults_from_setup,
)


if TYPE_CHECKING:
    from training.utils.rl.rollout.setup import RolloutSetup

logger = logging.getLogger(__name__)

_MAX_LIVE_PER_SIDECAR = 128
_FORWARDER_PORT = 18765


@dataclass
class _SidecarSlot:
    sidecar: TITOSidecar
    socket_dir: Path | None = None
    live: int = 0
    context_exhausted: set[str] = field(default_factory=set)

    def record_chat_outcome(self, trajectory_id: str, code: str | None) -> None:
        if code == "tito_context_overflow":
            self.context_exhausted.add(trajectory_id)
        elif code is None:
            self.context_exhausted.discard(trajectory_id)


def _observe_task(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        task.exception()


class _SessionPool:
    """Own started SDK instances and budget active traces on each instance.

    Each pool serves one sampler and renderer configuration. The SDK
    instance owns the trajectory engine, the HTTP handler and terminal history.
    The runner's registry only selects that instance and accounts for capacity.
    """

    def __init__(
        self,
        start_sidecar: Callable[[], Awaitable[_SidecarSlot]],
        *,
        max_live_per_sidecar: int,
        socket_root: tempfile.TemporaryDirectory[str] | None = None,
    ) -> None:
        if max_live_per_sidecar < 1:
            raise ValueError("max_live_per_sidecar must be positive")
        self._start_sidecar = start_sidecar
        self._socket_root = socket_root
        self._max_live = max_live_per_sidecar
        self._slots: list[_SidecarSlot] = []
        self._active: dict[str, _SidecarSlot] = {}
        self._settling: dict[str, asyncio.Task[TITOTrajectoryArtifact]] = {}
        self._open_lock = asyncio.Lock()
        self._close_task: asyncio.Task[None] | None = None

    @classmethod
    def for_harbor(
        cls, setup: RolloutSetup, renderer_name: str, evidence_root: Path
    ) -> _SessionPool:
        from training.renderer.tito import build_sidecar_tito_renderer

        if not isinstance(setup.sampler, DeploymentSampler):
            raise ValueError("Central Harbor TITO requires a fixed DeploymentSampler")
        require_harbor_request_policy()
        renderer = build_sidecar_tito_renderer(setup.tokenizer, renderer_name)
        evidence_root = evidence_root.resolve()
        engine_options = build_engine_options(
            {
                "max_context_tokens": resolve_max_context_tokens(setup),
                "max_output_tokens": int(setup.sample_kwargs["max_tokens"]),
                "call_classifier": "adapter_metadata",
                "sampling_defaults": sampling_defaults_from_setup(setup),
            }
        )

        socket_root = tempfile.TemporaryDirectory(prefix="fw-tito-")

        async def start_slot() -> _SidecarSlot:
            directory = Path(tempfile.mkdtemp(dir=socket_root.name))
            sidecar = HarborTITOSidecar.from_deployment_sampler(
                setup.sampler,
                renderer=renderer,
                failure_trace_config=TITOFailureTraceConfig(
                    root_dir=evidence_root / "failures"
                ),
                **engine_options,
            )
            slot = _SidecarSlot(sidecar, directory)
            try:
                await sidecar._start_unix(
                    directory / "sdk.sock",
                    forwarded_port=_FORWARDER_PORT,
                    on_chat_outcome=slot.record_chat_outcome,
                )
            except BaseException:
                try:
                    await sidecar.close()
                    directory.rmdir()
                except Exception as cleanup_error:
                    logger.warning(
                        "Central TITO startup cleanup failed: %s",
                        type(cleanup_error).__name__,
                    )
                raise
            return slot

        return cls(
            start_slot,
            max_live_per_sidecar=_MAX_LIVE_PER_SIDECAR,
            socket_root=socket_root,
        )

    async def open(
        self,
        *,
        serving_affinity_key: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        drift_policy: TrajectoryDriftPolicy | None = None,
    ) -> TITOTrajectoryEndpoint:
        async with self._open_lock:
            if self._close_task is not None:
                raise RuntimeError("central TITO owner is closing")
            slot = next(
                (slot for slot in self._slots if slot.live < self._max_live), None
            )
            if slot is None:
                slot = await self._start_sidecar()
                self._slots.append(slot)
            endpoint = await slot.sidecar.create_trajectory_async(
                serving_affinity_key=serving_affinity_key,
                metadata=metadata,
                drift_policy=drift_policy,
            )
            self._active[endpoint.trajectory_id] = slot
            slot.live += 1
            return endpoint

    def route(self, trajectory_id: str) -> TITOSidecar:
        if self._close_task is not None:
            raise RuntimeError("central TITO owner is closing")
        return self._slot_for(trajectory_id).sidecar

    def context_exhausted(self, trajectory_id: str) -> bool:
        slot = self._active.get(trajectory_id)
        return slot is not None and trajectory_id in slot.context_exhausted

    def socket_dir(self, trajectory_id: str) -> Path:
        directory = self._slot_for(trajectory_id).socket_dir
        if directory is None:
            raise ValueError(
                "central Harbor TITO requires a private Unix socket directory"
            )
        return directory

    def _slot_for(self, trajectory_id: str) -> _SidecarSlot:
        slot = self._active.get(trajectory_id)
        if slot is None:
            raise TITOError(
                "tito_trajectory_not_found", 404, "unknown central TITO trajectory"
            )
        return slot

    async def seal(self, trajectory_id: str) -> TITOTrajectoryArtifact:
        return await self._terminalize(
            trajectory_id, self.route(trajectory_id).finish_trajectory
        )

    async def abandon(self, trajectory_id: str, reason: str) -> TITOTrajectoryArtifact:
        sidecar = self.route(trajectory_id)
        return await self._terminalize(
            trajectory_id, lambda tid: sidecar.abandon_trajectory(tid, reason)
        )

    async def fail(self, trajectory_id: str, reason: str) -> TITOTrajectoryArtifact:
        sidecar = self.route(trajectory_id)
        return await self._terminalize(
            trajectory_id, lambda tid: sidecar.fail_trajectory(tid, reason)
        )

    async def _terminalize(
        self,
        trajectory_id: str,
        operation: Callable[[str], Awaitable[TITOTrajectoryArtifact]],
    ) -> TITOTrajectoryArtifact:
        if trajectory_id in self._settling:
            raise RuntimeError("central TITO trajectory is already settling")
        task = asyncio.create_task(self._settle(trajectory_id, operation))
        self._settling[trajectory_id] = task
        task.add_done_callback(_observe_task)
        return await asyncio.shield(task)

    async def _settle(
        self,
        trajectory_id: str,
        operation: Callable[[str], Awaitable[TITOTrajectoryArtifact]],
    ) -> TITOTrajectoryArtifact:
        try:
            artifact = await operation(trajectory_id)
        except BaseException:
            # The SDK may retire a trajectory before surfacing a diagnostic
            # error. Only the SDK can tell whether the slot is still live.
            slot = self._active.get(trajectory_id)
            if slot is not None:
                try:
                    retired = slot.sidecar._engine_for(trajectory_id).is_terminal
                except TITOError as error:
                    retired = error.code == "tito_trajectory_not_found"
                if retired:
                    self._release_slot(trajectory_id)
            raise
        else:
            self._release_slot(trajectory_id)
            return artifact
        finally:
            self._settling.pop(trajectory_id, None)

    def _release_slot(self, trajectory_id: str) -> None:
        slot = self._active.pop(trajectory_id, None)
        if slot is not None:
            slot.live -= 1
            slot.context_exhausted.discard(trajectory_id)

    async def abandon_if_open(self, trajectory_id: str) -> None:
        """Settle a trial whose caller exited before artifact handoff."""
        pending = self._settling.get(trajectory_id)
        if pending is not None:
            await asyncio.gather(asyncio.shield(pending), return_exceptions=True)
        if self._close_task is None and trajectory_id in self._active:
            await self.abandon(trajectory_id, "harbor_trial_ended")

    async def close(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
            self._close_task.add_done_callback(_observe_task)
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        async with self._open_lock:
            # A seal can be waiting for a transport task that only SDK
            # shutdown can retire. Stop settling before closing the SDK.
            pending = tuple(self._settling.values())
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self._settling.clear()
            results = await asyncio.gather(
                *(slot.sidecar.close() for slot in self._slots), return_exceptions=True
            )
            self._active.clear()
            self._slots.clear()
            if self._socket_root is not None:
                self._socket_root.cleanup()
        for result in results:
            if isinstance(result, BaseException):
                raise result
