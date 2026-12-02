"""Harbor environment for the isolated task VM and its pristine verifier."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from harbor.environments.base import ExecResult
from harbor.environments.e2b import E2BEnvironment
from harbor.models.task.config import NetworkMode, NetworkPolicy

from ...tito._cleanup import finish_before_teardown
from .config import require_e2b_versions
from .network import create_isolated_sandbox
from .tito import E2BTitoStage


class IsolatedTitoE2BEnvironment(E2BEnvironment):
    """Expose task containers to Harbor, and keep VM operations controller-only."""

    def __init__(
        self,
        environment_dir: Path,
        *,
        agent_template: str,
        verifier_template: str | None = None,
        verifier_timeout_seconds: int | None = None,
        **kwargs,
    ) -> None:
        require_e2b_versions()
        # Pinned Harbor uses these two build-context roles for single-step tasks.
        if environment_dir.name not in {"environment", "tests"}:
            raise ValueError("Unsupported isolated E2B build context")
        self._verifier = environment_dir.name == "tests"
        template = verifier_template if self._verifier else agent_template
        if not template:
            raise ValueError(
                "An isolated E2B template is required for this Harbor environment"
            )
        self._pinned_template = template
        self._stage: E2BTitoStage | None = None
        self._sandbox_timeout_seconds = (
            verifier_timeout_seconds if self._verifier else None
        )
        super().__init__(environment_dir=environment_dir, **kwargs)

    @property
    def environment_id(self) -> str:
        return self._pinned_template

    @property
    def capabilities(self):
        return super().capabilities.model_copy(
            update={
                "docker_compose": not self._verifier,
                "network_allowlist": False,
                "network_allowlist_hostnames": False,
                "network_allowlist_wildcard_hostnames": False,
                "network_allowlist_ipv4_addresses": False,
            }
        )

    def bind_stage(self, stage: E2BTitoStage, *, timeout_seconds: int) -> None:
        if (
            self._verifier
            or self._stage is not None
            or self._pinned_template != stage.template
        ):
            raise RuntimeError(
                "The isolated E2B stage cannot be bound to this environment"
            )
        self._stage = stage
        self._sandbox_timeout_seconds = timeout_seconds

    @property
    def _ops(self):
        if self._stage is None:
            raise RuntimeError("The isolated E2B task stage is unavailable")
        return self._stage.ops

    async def _apply_network_policy(self, network_policy: NetworkPolicy) -> None:
        if (
            network_policy.network_mode == NetworkMode.ALLOWLIST
            or network_policy.allowed_hosts
        ):
            raise ValueError("Isolated E2B cannot add task network exceptions")
        self.validate_network_policy_support(network_policy)

    async def start(self, force_build: bool) -> None:
        if force_build:
            raise ValueError("Isolated E2B requires an existing verified template")
        if not self._verifier and self._stage is None:
            raise RuntimeError("The isolated E2B task stage was not bound")
        timeout = self._sandbox_timeout_seconds
        if timeout is None or timeout <= 0:
            raise ValueError("Isolated E2B requires a finite Harbor timeout")
        try:
            started = time.monotonic()
            self._sandbox = await create_isolated_sandbox(
                self._pinned_template,
                timeout=timeout,
                sampler_hostname=self._stage.sampler_hostname if self._stage else None,
            )
            if self._stage is not None:
                self._stage.phase_timings["e2b_create_readback_seconds"] = (
                    time.monotonic() - started
                )
                await self._stage.prepare(self)
            await self.ensure_dirs(self._mount_targets(writable_only=True))
            await self._upload_environment_dir_after_start()
        except BaseException as error:
            try:
                await self.stop(delete=True)
            except Exception as cleanup_error:
                error.add_note(
                    f"E2B startup cleanup failed: {type(cleanup_error).__name__}"
                )
            raise

    async def stop(self, delete: bool) -> None:
        del delete
        sandbox = self._sandbox
        if sandbox is None:
            return

        async def release() -> None:
            try:
                if self._stage is not None:
                    try:
                        async with asyncio.timeout(10):
                            await self._stage.abandon_if_open()
                    finally:
                        await self._stage.retain_diagnostics()
            except Exception as error:
                self.logger.warning(
                    "Could not retain E2B TITO failure diagnostics (%s)",
                    type(error).__name__,
                )
            finally:
                self._sandbox = None
                try:
                    async with asyncio.timeout(15):
                        await sandbox.kill()
                except Exception as error:
                    self.logger.warning(
                        "Could not kill E2B sandbox before its lifetime bound (%s)",
                        type(error).__name__,
                    )

        await finish_before_teardown(release())

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if self._verifier:
            return await super().exec(command, cwd, env, timeout_sec, user)
        return await self.service_exec(
            command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user
        )

    async def service_exec(
        self,
        command: str,
        *,
        service: str | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if self._verifier:
            return await super().service_exec(
                command,
                service=service,
                cwd=cwd,
                env=env,
                timeout_sec=timeout_sec,
                user=user,
            )
        return await self._ops.exec(
            command,
            cwd=cwd if cwd is not None else self.task_env_config.workdir,
            env=self._merge_env(env),
            timeout_sec=timeout_sec,
            user=self._resolve_user(user),
            service=service,
        )

    async def upload_file(self, source_path, target_path):
        if self._verifier:
            await super().upload_file(source_path, target_path)
        else:
            await self._ops.upload_file(source_path, target_path)

    async def upload_dir(self, source_dir, target_dir):
        if self._verifier:
            await super().upload_dir(source_dir, target_dir)
        else:
            await self._ops.upload_dir(source_dir, target_dir)

    async def download_file(self, source_path, target_path):
        await self.service_download_file(source_path, target_path)

    async def service_download_file(self, source_path, target_path, *, service=None):
        if self._verifier:
            if not self.is_main_service(service):
                raise ValueError("A pristine verifier has only one service")
            await super().download_file(source_path, target_path)
        else:
            await self._ops.download_file(source_path, target_path, service=service)

    async def download_dir(self, source_dir, target_dir):
        await self.service_download_dir(source_dir, target_dir)

    async def service_download_dir(self, source_dir, target_dir, *, service=None):
        if self._verifier:
            if not self.is_main_service(service):
                raise ValueError("A pristine verifier has only one service")
            await super().download_dir(source_dir, target_dir)
        else:
            await self._ops.download_dir(source_dir, target_dir, service=service)

    async def is_dir(self, path, user=None):
        if self._verifier:
            return await super().is_dir(path, user)
        return await self._ops.is_dir(path, user=self._resolve_user(user))

    async def is_file(self, path, user=None):
        if self._verifier:
            return await super().is_file(path, user)
        return await self._ops.is_file(path, user=self._resolve_user(user))

    async def stop_service(self, service: str) -> None:
        if self._verifier:
            await super().stop_service(service)
        else:
            await self._ops.stop_service(service)
