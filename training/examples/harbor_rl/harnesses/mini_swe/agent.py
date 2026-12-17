"""Harbor Mini-SWE agent configured for its environment-local TITO sidecar."""

from __future__ import annotations

from functools import partial
from typing import Any

from harbor.agents.installed.mini_swe_agent import MiniSweAgent
from harbor.agents.model_connection import ResolvedModelConnection
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from training.examples.harbor_rl.harnesses.exec import exec_harness
from training.examples.harbor_rl.tito.harness import TitoHarnessMixin

from .constants import _MINI_SWE_VENV, PINNED_MINI_SWE_VERSION


class ConfigurableMiniSweAgent(TitoHarnessMixin, MiniSweAgent):
    """Run Mini-SWE inside Harbor while keeping policy state in the sandbox."""

    # Harbor records model metadata before install. The isolated TITO
    # connection is available only after install opens the trusted runtime.
    MODEL_CONNECTION = None

    def __init__(
        self,
        *args: Any,
        context_limit: int,
        output_limit: int,
        tool_timeout_seconds: int,
        max_turns: int | None = None,
        **kwargs: Any,
    ) -> None:
        del context_limit
        kwargs.pop("model_name", None)
        agent_config: dict[str, Any] = {
            "environment": {
                "timeout": int(tool_timeout_seconds),
            }
        }
        if max_turns is not None:
            if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
                raise ValueError(f"max_turns must be a positive integer, got {max_turns!r}")
            agent_config["agent"] = {"step_limit": int(max_turns)}
        super().__init__(
            *args,
            model_name="openai/policy",
            max_tokens=int(output_limit),
            config=agent_config,
            **kwargs,
        )

    @property
    def model_connection(self) -> ResolvedModelConnection:
        if not self._policy_base_url or not self._policy_api_key:
            raise RuntimeError("Mini-SWE requires an authenticated TITO endpoint")
        env = {
            "MSWEA_API_KEY": self._policy_api_key,
            "OPENAI_API_KEY": self._policy_api_key,
            "OPENAI_BASE_URL": self._policy_base_url,
            "OPENAI_API_BASE": self._policy_base_url,
            "LITELLM_LOCAL_MODEL_COST_MAP": "true",
        }
        return ResolvedModelConnection(
            provider="openai",
            api_key=self._policy_api_key,
            base_url=self._policy_base_url,
            configured_base_url=self._policy_base_url,
            env=env,
        )

    def get_version_command(self) -> str:
        return (
            "command -v python3 >/dev/null && command -v mini-swe-agent >/dev/null 2>&1 && "
            f"{_MINI_SWE_VENV}/bin/python -c "
            "'from importlib.metadata import version; print(version(\"mini-swe-agent\"))'"
        )

    async def install(self, environment: BaseEnvironment) -> None:
        present = await environment.exec(command=self.get_version_command())
        expected = self._version or PINNED_MINI_SWE_VERSION
        if present.return_code or (present.stdout or "").strip() != expected:
            raise RuntimeError(f"Mini-SWE {expected} and Python 3 are required in the prepared task image")
        self._version = expected
        await self._open_tito(environment)

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        await self._run_with_tito(
            environment,
            super().run(instruction, environment, context),
            process_pattern="[m]ini-swe-agent --yolo",
            context_error=RuntimeError,
        )

    async def exec_as_agent(
        self,
        environment: BaseEnvironment,
        command: str,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> Any:
        executor = super().exec_as_agent
        # Harbor generates this CLI pipeline; install/config writes remain
        # short execs. The upstream-run regression checks this adapter seam.
        if "mini-swe-agent --yolo " in command and command.endswith("| tee /logs/agent/mini-swe-agent.txt"):
            return await exec_harness(
                partial(executor, cwd=cwd),
                environment,
                command="set -o pipefail; " + command,
                log_path="/logs/agent/mini-swe-agent.txt",
                env=env,
                timeout_sec=timeout_sec,
            )
        return await executor(environment, command=command, env=env, cwd=cwd, timeout_sec=timeout_sec)


__all__ = ["ConfigurableMiniSweAgent"]
