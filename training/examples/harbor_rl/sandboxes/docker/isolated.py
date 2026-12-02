"""Harbor Docker adapter for a fixed trial-local isolated network."""

from __future__ import annotations

import json
import os
import re
from functools import cache
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.config import NetworkMode

from .compose_policy import reject_task_dotenv
from .tito import _docker_output, _require_restricted_host_config

_DOCKER_CLI_ENV = (
    "PATH",
    "HOME",
    "DOCKER_CONFIG",
    "DOCKER_CONTEXT",
    "DOCKER_HOST",
    "DOCKER_CERT_PATH",
    "DOCKER_TLS",
    "DOCKER_TLS_VERIFY",
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from harbor.environments.base import EnvironmentCapabilities
    from harbor.models.task.config import NetworkPolicy


@cache
def _require_validated_harbor() -> None:
    if version("harbor") != "0.21.0":
        raise RuntimeError("Isolated Docker TITO requires Harbor 0.21.0")


class IsolatedTitoDockerEnvironment(DockerEnvironment):
    """Use the isolated Compose bridge for every task phase."""

    def __init__(
        self,
        *,
        extra_docker_compose: list[Path],
        verifier_overlay: str | None = None,
        **kwargs: Any,
    ) -> None:
        _require_validated_harbor()
        # For a separate verifier Harbor copies environment kwargs and clears
        # the agent's overlays. Accept only our verifier-only overlay there.
        self._is_pristine_verifier = (
            not extra_docker_compose and verifier_overlay is not None
        )
        if not extra_docker_compose and verifier_overlay is not None:
            extra_docker_compose = [Path(verifier_overlay)]
        if len(extra_docker_compose) != 1:
            raise ValueError(
                "Isolated Docker TITO requires one controller-owned Compose overlay"
            )
        self._tito_overlay = extra_docker_compose[0]
        super().__init__(extra_docker_compose=extra_docker_compose, **kwargs)

    @property
    def _docker_compose_paths(self) -> list[Path]:
        # Task services are frozen in the controller-owned overlay. Compose
        # must never load the original task file.
        return [
            path
            for path in super()._docker_compose_paths
            if not path.is_relative_to(self.environment_dir)
        ]

    def _compose_env_vars(self, include_os_env: bool = True) -> dict[str, str]:
        env = self._compose_infra_env_vars()
        if include_os_env:
            env.update(
                {
                    name: os.environ[name]
                    for name in _DOCKER_CLI_ENV
                    if name in os.environ
                }
            )
        env["COMPOSE_DISABLE_ENV_FILE"] = "1"
        return env

    async def start(self, force_build: bool) -> None:
        if self._is_pristine_verifier:
            reject_task_dotenv(self.environment_dir)
            if any(
                (self.environment_dir / filename).exists()
                for filename in ("docker-compose.yaml", "docker-compose.yml")
            ):
                raise ValueError(
                    "The isolated verifier cannot add Docker Compose services"
                )
        elif await self._is_rootless_docker():
            # Rootless Docker maps UID/GID 0 to the runner account that owns
            # the private bind mounts. The sidecar still runs without capabilities.
            overlay = self._tito_overlay
            compose = json.loads(overlay.read_text(encoding="utf-8"))
            compose["services"]["tito"]["user"] = "0:0"
            overlay.write_text(json.dumps(compose), encoding="utf-8")
        await super().start(force_build)
        if self._is_pristine_verifier:
            result = await self._run_docker_compose_command(["ps", "-q", "-a"])
            container = (result.stdout or "").strip()
            if not re.fullmatch(r"(?:[0-9a-f]{12}|[0-9a-f]{64})", container):
                raise RuntimeError("Expected one isolated verifier container")
            output = await _docker_output(
                "inspect",
                "--format",
                '{"host":{{json .HostConfig}},"mounts":{{json .Mounts}}}',
                container,
            )
            inspection = json.loads(output)
            host = inspection["host"]
            _require_restricted_host_config(host)
            if host["NetworkMode"] != "none":
                raise RuntimeError("The pristine verifier must have no Docker network")
            verifier_dir = self.trial_paths.verifier_dir.resolve()
            if any(
                mount["Type"] == "bind"
                and Path(mount["Source"]).resolve() != verifier_dir
                for mount in inspection["mounts"]
            ):
                raise RuntimeError("The pristine verifier has unexpected bind mounts")

    @staticmethod
    def _requires_egress_control(
        *,
        startup_network_policy: NetworkPolicy,
        phase_network_policies: Sequence[NetworkPolicy],
    ) -> bool:
        # A separate network helper would add a peer on the isolated bridge.
        return False

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return super().capabilities.model_copy(
            update={"disable_internet": True, "dynamic_network_policy": True}
        )

    async def _apply_network_policy(self, network_policy: NetworkPolicy) -> None:
        # Harbor may restore its baseline between phases. The actual Compose
        # network continues to enforce the same offline policy.
        if (
            network_policy.allowed_hosts
            or network_policy.network_mode == NetworkMode.ALLOWLIST
        ):
            raise ValueError("Isolated Docker TITO cannot enable network allowlists")
        self.validate_network_policy_support(network_policy)
