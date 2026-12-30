"""Extension point for registered Harbor E2B backends.

The built-in isolated E2B path continues to use prepared template pins. A
backend supplies its own task preparation, stage, and Harbor environment
configuration when task images are registered by another system.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any, Protocol


class HarborTrialBackend(Protocol):
    async def prepare_task(
        self, row: Mapping[str, Any], task_config: Any
    ) -> Any:
        """Return an immutable plan for one task, shared across its retries."""

    def create_stage(
        self,
        *,
        bundle: Path,
        task_config: Any,
        template: Mapping[str, Any],
        launch_spec: Mapping[str, Any],
        artifacts: Path,
        plan: Any,
    ) -> Any:
        """Create a fresh TITO stage for one physical trial."""

    def configure_environment(
        self,
        environment: MutableMapping[str, Any],
        *,
        stage: Any,
        task_config: Any,
        plan: Any,
    ) -> None:
        """Set the Harbor environment import path and provider kwargs."""

    def configure_trial(self, config: Any, *, plan: Any) -> Any:
        """Return the validated TrialConfig with backend-owned artifact routes."""


__all__ = ["HarborTrialBackend"]
