"""Local Harbor handoff from the runner's TITO pool."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from fireworks.training.sdk import TITOTrajectoryArtifact, TITOTrajectoryEndpoint

from training.examples.tito_centralized_local._session_pool import _SessionPool

logger = logging.getLogger(__name__)

_SOCKET_DIR = "/run/fireworks-tito"
_SOCKET_PATH = f"{_SOCKET_DIR}/sdk.sock"


@dataclass(slots=True)
class _CentralTrial:
    pool: _SessionPool
    endpoint: TITOTrajectoryEndpoint

    def mount(self) -> dict[str, Any]:
        return {
            "type": "bind",
            "source": str(self.pool.socket_dir(self.endpoint.trajectory_id)),
            "target": _SOCKET_DIR,
            "read_only": True,
        }

    def context_exhausted(self) -> bool:
        return self.pool.context_exhausted(self.endpoint.trajectory_id)

    async def abandon_if_open(
        self, _exc_type: Any, error: BaseException | None, _traceback: Any
    ) -> None:
        try:
            await self.pool.abandon_if_open(self.endpoint.trajectory_id)
        except Exception as cleanup_error:
            if error is None:
                raise
            logger.warning(
                "Central TITO abandonment failed: %s", type(cleanup_error).__name__
            )

    async def settle(self, status: str, reason: str | None) -> TITOTrajectoryArtifact:
        trajectory_id = self.endpoint.trajectory_id
        if status == "completed":
            artifact = await self.pool.seal(trajectory_id)
        elif status == "failed":
            artifact = await self.pool.fail(trajectory_id, reason or "agent_failed")
        else:
            artifact = await self.pool.abandon(
                trajectory_id, reason or "agent_abandoned"
            )
        return artifact
