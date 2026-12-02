"""Pi configured for the experimental runner-owned TITO socket."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

from harbor.agents.installed.base import NonZeroAgentExitCodeError, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from fireworks.training.sdk import TITOTrajectoryEndpoint

from training.examples.harbor_rl.harnesses.pi.agent import (
    _CONFIG_HOME,
    _MODELS_PATH,
    ConfigurablePi,
)
from training.examples.harbor_rl.harnesses.exec import upload_private_text

from . import _uds_forwarder
from ._central_trial import _SOCKET_PATH

_FORWARDER_PATH = f"{_CONFIG_HOME}/forward.py"
_FORWARDER_READY = f"{_CONFIG_HOME}/forward.pid"
logger = logging.getLogger(__name__)


class CentralizedPi(ConfigurablePi):
    """Pi using only a scoped bearer and a local forwarding socket."""

    def _bind_centralized_policy(
        self, endpoint: TITOTrajectoryEndpoint, *, context_exhausted: Callable[[], bool]
    ) -> None:
        self._context_exhausted = context_exhausted
        self._central_status: tuple[str, str | None] = (
            "abandoned",
            "agent_not_started",
        )
        self._policy_base_url = endpoint.openai_base_url
        self._policy_api_key = endpoint.api_key

    async def _install_forwarder(self, environment: BaseEnvironment) -> None:
        port = urlsplit(self._policy_base_url).port
        setup = await environment.exec(
            command=f"mkdir -p {_CONFIG_HOME}; rm -f {_FORWARDER_READY}"
        )
        if setup.return_code != 0 or port is None:
            raise RuntimeError("Central TITO forwarder setup failed")
        await upload_private_text(
            environment,
            content=Path(_uds_forwarder.__file__).read_text(encoding="utf-8"),
            remote_path=_FORWARDER_PATH,
        )
        started = await environment.exec(
            command=(
                f"nohup python3 {_FORWARDER_PATH} {_SOCKET_PATH} {port} --ready {_FORWARDER_READY} "
                f">/tmp/fireworks-tito-forwarder.log 2>&1 </dev/null & "
                f"pid=$!; for i in $(seq 1 100); do test -s {_FORWARDER_READY} && exit 0; "
                'kill -0 "$pid" 2>/dev/null || exit 1; sleep 0.02; done; kill "$pid"; exit 1'
            )
        )
        if started.return_code != 0:
            raise RuntimeError(
                "Central TITO forwarder could not reach the mounted Unix socket or bind loopback"
            )

    async def _run_with_forwarder(
        self, instruction: str, environment: BaseEnvironment
    ) -> None:
        try:
            await self._run_pi(instruction, environment)
            if self._context_exhausted():
                raise NonZeroAgentExitCodeError("TITO context budget exhausted")
        except asyncio.CancelledError:
            self._central_status = ("abandoned", "agent_cancelled")
            raise
        except BaseException as exc:
            reason = (
                "context_budget_exhausted"
                if self._context_exhausted()
                else type(exc).__name__
            )
            self._central_status = ("failed", reason)
            raise
        else:
            self._central_status = ("completed", None)
        finally:
            self._policy_api_key = ""
            try:
                async with asyncio.timeout(2):
                    await environment.exec(
                        command=(
                            f"if test -s {_FORWARDER_READY}; then "
                            f'kill "$(cat {_FORWARDER_READY})" 2>/dev/null || true; '
                            f"fi; rm -f {_FORWARDER_READY} {_MODELS_PATH}"
                        )
                    )
            except Exception as error:
                logger.warning(
                    "Central TITO forwarder cleanup failed: %s", type(error).__name__
                )

    async def install(self, environment: BaseEnvironment) -> None:
        # Use the already prepared image; this example owns its own transport.
        result = await environment.exec(
            command=". ~/.nvm/nvm.sh 2>/dev/null || true; pi --version",
        )
        if result.return_code or self.parse_version(result.stdout or "") != self._version:
            raise RuntimeError("The prepared task image has the wrong Pi version")
        await self._install_forwarder(environment)

    @with_prompt_template
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        del context
        await self._run_with_forwarder(instruction, environment)
