"""Shared Harbor harness lifecycle for an isolated TITO policy."""

from __future__ import annotations

import asyncio
import logging
import shlex
from typing import TYPE_CHECKING, Any, Protocol

from harbor.agents.installed.base import NonZeroAgentExitCodeError

from training.examples.harbor_rl.tito._cleanup import finish_before_teardown
from training.examples.harbor_rl.harnesses.exec import quiesce_harness_process

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from harbor.environments.base import BaseEnvironment

logger = logging.getLogger(__name__)


class _PolicyRuntime(Protocol):
    async def open(self, environment: BaseEnvironment) -> dict[str, str]: ...

    async def context_exhausted(self, environment: BaseEnvironment) -> bool: ...

    async def terminalize(
        self, environment: BaseEnvironment, *, status: str, reason: str | None = None
    ) -> None: ...


class TitoHarnessMixin:
    """Bind a provider-owned sidecar before running one Harbor harness."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._isolated_sidecar: _PolicyRuntime | None = None
        self._policy_base_url = ""
        self._policy_api_key = ""

    def _bind_policy_runtime(self, runtime: _PolicyRuntime) -> None:
        self._isolated_sidecar = runtime

    def _policy_runtime(self) -> _PolicyRuntime:
        if self._isolated_sidecar is None:
            raise RuntimeError("Harbor harness requires an isolated TITO runtime")
        return self._isolated_sidecar

    async def _open_tito(self, environment: BaseEnvironment) -> None:
        endpoint = await self._policy_runtime().open(environment)
        self._policy_base_url = endpoint["openai_base_url"]
        self._policy_api_key = endpoint["api_key"]

    async def _run_with_tito(
        self,
        environment: BaseEnvironment,
        harness_run: Awaitable[Any],
        *,
        process_pattern: str,
        credential_path: str | None = None,
        context_error: type[Exception] = NonZeroAgentExitCodeError,
    ) -> None:
        try:
            runtime = self._policy_runtime()
        except RuntimeError:
            if asyncio.iscoroutine(harness_run):
                harness_run.close()
            raise

        async def settle(error: BaseException | None, context_exhausted: bool) -> None:
            status, reason = "completed", None
            try:
                if error is not None:
                    try:
                        async with asyncio.timeout(8):
                            await quiesce_harness_process(
                                environment, process_pattern=process_pattern
                            )
                    except Exception as exc:
                        error.add_note(
                            f"Harness process cleanup failed: {type(exc).__name__}"
                        )
                    if isinstance(error, asyncio.CancelledError):
                        status, reason = "abandoned", "agent_cancelled"
                    else:
                        status, reason = "failed", type(error).__name__
                        if not context_exhausted:
                            try:
                                context_exhausted = await runtime.context_exhausted(
                                    environment
                                )
                            except Exception as exc:
                                error.add_note(
                                    f"TITO context check failed: {type(exc).__name__}"
                                )
                        if context_exhausted:
                            reason = "context_budget_exhausted"
                async with asyncio.timeout(60 if error is not None else None):
                    await runtime.terminalize(environment, status=status, reason=reason)
            finally:
                self._policy_api_key = ""
                if credential_path is not None:
                    try:
                        async with asyncio.timeout(2):
                            result = await environment.exec(
                                command=f"rm -f -- {shlex.quote(credential_path)}"
                            )
                            if result.return_code:
                                logger.warning(
                                    "Could not remove the TITO trajectory credential"
                                )
                    except Exception as exc:
                        logger.warning(
                            "TITO credential cleanup failed: %s", type(exc).__name__
                        )

        context_exhausted = False
        try:
            await harness_run
            context_exhausted = await runtime.context_exhausted(environment)
            if context_exhausted:
                raise context_error("context_budget_exhausted")
        except BaseException as exc:
            try:
                await finish_before_teardown(settle(exc, context_exhausted))
            except asyncio.CancelledError as cleanup:
                if not isinstance(exc, asyncio.CancelledError):
                    cleanup.add_note(
                        f"Harness failed before cancellation: {type(exc).__name__}"
                    )
                    raise
                for note in getattr(cleanup, "__notes__", ()):
                    exc.add_note(note)
            except Exception as cleanup:
                exc.add_note(f"TITO policy cleanup failed: {type(cleanup).__name__}")
            raise
        else:
            await finish_before_teardown(settle(None, False))
