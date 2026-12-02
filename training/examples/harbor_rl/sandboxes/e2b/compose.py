"""Harbor Compose commands and file transfers through an isolated E2B VM."""

from __future__ import annotations

import shlex
import tempfile
from contextlib import aclosing, suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from e2b import CommandExitException
from harbor.environments.base import ExecResult
from harbor.environments.dind_compose import DinDComposeOps
from harbor.environments.tar_transfer import (
    extract_dir_from_file,
    pack_dir_to_file,
    remote_pack_command,
    remote_unpack_command,
)

from training.utils.termination import run_in_thread


class E2BComposeOps(DinDComposeOps):
    """Execute Harbor operations against a controller-owned Compose project."""

    def __init__(
        self, environment: Any, *, project: str, compose_path: str, services: set[str]
    ) -> None:
        super().__init__()
        self._env = environment
        self._project = project
        self._compose_path = compose_path
        if "tito" in services:
            raise ValueError("TITO is a controller-owned Compose service")
        self._services = frozenset({"main", *services})

    @property
    def _sandbox(self) -> Any:
        sandbox = self._env._sandbox
        if sandbox is None:
            raise RuntimeError("E2B Compose sandbox is unavailable")
        return sandbox

    def _require_task_service(self, service: str | None) -> None:
        if service is not None and service not in self._services:
            raise ValueError("Harbor can only address the task's Compose services")

    async def _host_exec(
        self, command: str, timeout_sec: int | None = None
    ) -> ExecResult:
        try:
            result = await self._sandbox.commands.run(
                command, user="root", timeout=timeout_sec
            )
        except CommandExitException as exc:
            result = exc
        return ExecResult(
            stdout=result.stdout, stderr=result.stderr, return_code=result.exit_code
        )

    async def _compose_exec(
        self, subcommand: list[str], timeout_sec: int | None = None
    ) -> ExecResult:
        command = shlex.join(
            [
                "docker",
                "compose",
                "--env-file",
                "/dev/null",
                "--project-name",
                self._project,
                "--file",
                self._compose_path,
                *subcommand,
            ]
        )
        return await self._host_exec(command, timeout_sec)

    async def _stage_file_to_host(
        self, source_path: Path | str, host_path: str
    ) -> None:
        with Path(source_path).open("rb") as source:
            await self._sandbox.files.write(
                host_path,
                source,
                user="root",
                request_timeout=self._CP_FILE_TIMEOUT_SEC,
            )

    async def _stage_dir_to_host(self, source_dir: Path | str, host_dir: str) -> None:
        archive = f"{host_dir}-{uuid4().hex}.tar.gz"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "upload.tar.gz"
            await run_in_thread(pack_dir_to_file, source_dir, path)
            try:
                await self._stage_file_to_host(path, archive)
                result = await self._host_exec(
                    remote_unpack_command(archive, host_dir), self._CP_DIR_TIMEOUT_SEC
                )
                if result.return_code:
                    raise RuntimeError("E2B could not unpack the uploaded task files")
            finally:
                with suppress(Exception):
                    await self._host_exec(shlex.join(["rm", "-f", "--", archive]), 10)

    async def _fetch_file_from_host(
        self, host_path: str, target_path: Path | str, *, max_bytes: int | None = None
    ) -> None:
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        source = await self._sandbox.files.read(
            host_path,
            format="stream",
            user="root",
            request_timeout=self._CP_FILE_TIMEOUT_SEC,
        )
        async with aclosing(source):
            with tempfile.TemporaryDirectory(dir=target.parent) as directory:
                temporary = Path(directory) / target.name
                with temporary.open("wb") as output:
                    received = 0
                    async for chunk in source:
                        received += len(chunk)
                        if max_bytes is not None and received > max_bytes:
                            raise ValueError("E2B file exceeded its transfer limit")
                        output.write(chunk)
                temporary.replace(target)

    async def _fetch_dir_from_host(
        self, host_dir: str, target_dir: Path | str, *, max_bytes: int | None = None
    ) -> None:
        archive = f"{host_dir}-{uuid4().hex}.tar.gz"
        try:
            result = await self._host_exec(
                remote_pack_command(host_dir, archive),
                self._CP_DIR_TIMEOUT_SEC,
            )
            if result.return_code:
                raise RuntimeError("E2B could not archive the task files")
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "download.tar.gz"
                await self._fetch_file_from_host(archive, path, max_bytes=max_bytes)
                await run_in_thread(extract_dir_from_file, path, target_dir)
        finally:
            with suppress(Exception):
                await self._host_exec(shlex.join(["rm", "-f", "--", archive]), 10)

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
        *,
        service: str | None = None,
    ) -> ExecResult:
        self._require_task_service(service)
        return await super().exec(command, cwd, env, timeout_sec, user, service=service)

    async def download_file(
        self, source_path: str, target_path: Path | str, *, service: str | None = None
    ) -> None:
        self._require_task_service(service)
        await super().download_file(source_path, target_path, service=service)

    async def download_dir(
        self, source_dir: str, target_dir: Path | str, *, service: str | None = None
    ) -> None:
        self._require_task_service(service)
        await super().download_dir(source_dir, target_dir, service=service)

    async def stop_service(self, service: str) -> None:
        self._require_task_service(service)
        await super().stop_service(service)
