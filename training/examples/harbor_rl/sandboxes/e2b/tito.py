"""Stage and seal one TITO trajectory inside a controller-owned E2B VM."""

from __future__ import annotations

import asyncio
import json
import shlex
import socket
import time
from collections.abc import Mapping
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from functools import partial
from ipaddress import IPv4Address
from pathlib import Path
from urllib.parse import urlsplit

from training.examples.harbor_rl.sandboxes._files import ArtifactReader
from training.utils.rl.async_rl.errors import RecoverableRolloutError
from training.examples.harbor_rl.tito._cleanup import finish_before_teardown
from training.examples.harbor_rl.tito.sidecar import (
    SIDECAR_ARTIFACT_MANIFEST_PATH,
    SIDECAR_ARTIFACT_PATH,
    SIDECAR_COMPLETE_PATH,
    SIDECAR_CONTEXT_OVERFLOW_PATH,
    SIDECAR_DEBUG_ROOT,
    SIDECAR_FAILURE_ROOT,
    SIDECAR_STDERR_PATH,
    SIDECAR_STDOUT_PATH,
    _SIDECAR_ARTIFACT_FINALIZATION_TIMEOUT_SECONDS,
    _SIDECAR_READY_TIMEOUT_SECONDS,
)

from ..docker.tito import (
    DOCKER_TITO_INSPECT_FORMAT,
    _PORT,
    attest_tito_project,
    build_isolated_tito_compose,
    read_tito_project_services,
    tito_network_names,
    tito_project_container_ids,
)
from .artifacts import _e2b_stream
from .compose import E2BComposeOps


_STAGE_ROOT = Path("/run/harbor-tito")
_COMPOSE_FILE = str(_STAGE_ROOT / "compose.json")
_RECEIPT_FILES = frozenset(
    {SIDECAR_COMPLETE_PATH, SIDECAR_ARTIFACT_MANIFEST_PATH, SIDECAR_ARTIFACT_PATH}
)


@dataclass
class E2BTitoStage:
    """Only the trusted VM host can publish the launch spec and read evidence."""

    bundle: Path
    template: str
    images: Mapping[str, tuple[str, str]]
    task_services: Mapping[str, dict]
    sampler_hostname: str
    verifier_template: str | None = None
    artifacts: Path = field(init=False, repr=False)
    phase_timings: dict[str, float] = field(default_factory=dict, init=False)
    _ops: E2BComposeOps | None = field(default=None, init=False, repr=False)
    _address: str = field(default="", init=False)
    _container: str = field(default="", init=False)
    _spec: str | None = field(default=None, init=False, repr=False)
    _bearer: str = field(default="", init=False, repr=False)
    _terminal: bool = field(default=False, init=False)
    _launched: bool = field(default=False, init=False)
    _debug_enabled: bool = field(default=False, init=False)

    @classmethod
    def sampler_host(cls, base_url: str) -> str:
        parsed = urlsplit(base_url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.port not in (None, 443)
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError("Isolated E2B TITO requires an HTTPS sampler on port 443")
        return parsed.hostname

    def bind_launch_spec(self, launch_spec: str) -> None:
        if self._spec is not None or self._launched:
            raise RuntimeError("An isolated E2B stage can only launch one trajectory")
        self._spec = launch_spec

    def issued_bearer(self) -> str:
        return self._bearer

    @property
    def ops(self) -> E2BComposeOps:
        if self._ops is None:
            raise RuntimeError("The isolated E2B task has not started")
        return self._ops

    async def _host(self, *args: str) -> str:
        result = await self.ops._host_exec(shlex.join(args), timeout_sec=10)
        if result.return_code != 0:
            raise RuntimeError("Isolated E2B TITO control command failed")
        return result.stdout or ""

    async def _compose(self, *args: str, timeout: int = 30) -> str:
        result = await self.ops._compose_exec(list(args), timeout_sec=timeout)
        if result.return_code != 0:
            raise RuntimeError(f"Isolated E2B Compose {args[0]} failed")
        return result.stdout or ""

    async def _write(
        self, destination: Path, value: str, *, once: bool = False
    ) -> None:
        staged = destination.with_suffix(".upload")
        files = self.ops._sandbox.files
        await files.write(str(staged), value, user="root", request_timeout=15)
        commit = 'mv -fT -- "$1" "$2"'
        if once:
            commit = 'ln -T -- "$1" "$2" 2>/dev/null || test -f "$2"; rm -f -- "$1"'
        await self._host(
            "sh",
            "-ec",
            f'chmod 0600 "$1"; {commit}',
            "sh",
            str(staged),
            str(destination),
        )

    async def prepare(self, environment) -> None:
        started = time.monotonic()
        self._ops = E2BComposeOps(
            environment,
            project="harbor-tito",
            compose_path=_COMPOSE_FILE,
            services=set(self.task_services),
        )
        if set(self.images) != {"main", "tito", *self.task_services}:
            raise ValueError(
                "E2B template images do not match the task's Compose services"
            )
        loop = asyncio.get_running_loop()
        records = await loop.getaddrinfo(
            self.sampler_hostname, 443, family=socket.AF_INET, type=socket.SOCK_STREAM
        )
        addresses = sorted({record[4][0] for record in records})
        if not addresses or any(
            not IPv4Address(address).is_global for address in addresses
        ):
            raise RuntimeError("The E2B sampler must resolve to public IPv4 addresses")
        hosts = tuple(f"{self.sampler_hostname}:{address}" for address in addresses)
        bundle = _STAGE_ROOT / "bundle.zip"
        task_services = {
            name: {
                key: value
                for key, value in spec.items()
                if key not in {"image", "build", "pull_policy"}
            }
            | {"image": self.images[name][0], "pull_policy": "never"}
            for name, spec in self.task_services.items()
        }
        document = build_isolated_tito_compose(
            root=_STAGE_ROOT,
            bundle=bundle,
            image=self.images["tito"][0],
            tito_user="0:0",
            task_services=task_services,
        )
        document["services"]["main"].update(
            image=self.images["main"][0],
            command=["sh", "-c", "sleep infinity"],
            environment=environment._startup_env(),
        )
        document["services"]["tito"]["extra_hosts"] = list(hosts)
        await self._host(
            "install",
            "-d",
            "-m",
            "0700",
            str(_STAGE_ROOT),
            *(
                str(_STAGE_ROOT / subdir)
                for subdir in ("input", "control", "signal", "artifacts")
            ),
        )
        await self.ops._stage_file_to_host(self.bundle, str(bundle))
        await self._write(
            Path(_COMPOSE_FILE), json.dumps(document, separators=(",", ":"))
        )
        compose_started = time.monotonic()
        await self._compose(
            "up", "--detach", "--wait", "--no-build", "--pull", "never", timeout=60
        )
        self.phase_timings["e2b_compose_start_seconds"] = (
            time.monotonic() - compose_started
        )
        containers = tito_project_container_ids(
            await self._compose("ps", "-q", "-a"), task_services
        )
        output = await self._host(
            "docker", "inspect", "--format", DOCKER_TITO_INSPECT_FORMAT, *containers
        )
        services = read_tito_project_services(output, task_services)
        for name, service in services.items():
            if service["image"] != self.images[name][1]:
                raise RuntimeError(
                    "A running E2B Compose service does not match its pinned image"
                )
            if name != "tito" and any(
                mount["Type"] != "volume" for mount in service["mounts"]
            ):
                raise RuntimeError("E2B task containers cannot bind-mount VM paths")
        networks = json.loads(
            await self._host(
                "docker", "network", "inspect", *tito_network_names(services)
            )
        )
        self._container, self._address = attest_tito_project(
            services,
            networks,
            root=_STAGE_ROOT,
            image=self.images["tito"][1],
            task_services=task_services,
            tito_hosts=hosts,
        )
        self.phase_timings["e2b_tito_stage_seconds"] = time.monotonic() - started

    async def _wait_for_artifact(self, name: str, timeout: float) -> None:
        path = _STAGE_ROOT / "artifacts" / name
        failed = path.with_name("FAILED")
        command = (
            'if test -f "$1" && ! test -L "$1"; then printf ready; '
            'elif test -e "$2" || test "$(docker inspect -f "{{.State.Running}}" "$3")" != true; '
            "then printf stopped; fi"
        )
        async with asyncio.timeout(timeout):
            while True:
                state = await self._host(
                    "sh", "-ec", command, "sh", str(path), str(failed), self._container
                )
                if state == "ready":
                    return
                if state == "stopped":
                    raise RuntimeError(
                        "Trusted E2B TITO service stopped before publishing evidence"
                    )
                await asyncio.sleep(0.25)

    async def open(self, environment) -> dict[str, str]:
        del environment
        spec, self._spec = self._spec, None
        if not self._address or spec is None:
            raise RuntimeError(
                "An isolated E2B TITO stage must be attested before launch"
            )
        launch_options = json.loads(spec)
        trajectory_id = launch_options["trajectory_id"]
        self._debug_enabled = bool(launch_options.get("debug_enabled"))
        path = _STAGE_ROOT / "input" / "spec.json"
        await self._write(path.with_name("address"), self._address)

        async def remove_spec() -> None:
            await self._host(
                "rm", "-f", "--", str(path), str(path.with_suffix(".upload"))
            )

        self._launched = True
        started = time.monotonic()
        try:
            await self._write(path, spec)
            try:
                await self._wait_for_artifact(
                    "endpoint.json", _SIDECAR_READY_TIMEOUT_SECONDS
                )
            except TimeoutError as exc:
                raise TimeoutError(
                    f"TITO sidecar did not become ready within {_SIDECAR_READY_TIMEOUT_SECONDS}s"
                ) from exc
            data = bytearray()
            async with aclosing(
                self._stream(_STAGE_ROOT / "artifacts" / "endpoint.json", 10)
            ) as stream:
                async for block in stream:
                    if len(data) + len(block) > 16384:
                        raise RuntimeError("E2B TITO endpoint exceeded its size limit")
                    data.extend(block)
            endpoint = json.loads(data)
            url = f"http://{self._address}:{_PORT}/trajectories/{trajectory_id}/v1"
            if (
                endpoint["trajectory_id"] != trajectory_id
                or endpoint["openai_base_url"] != url
                or not endpoint["api_key"]
            ):
                raise RuntimeError("E2B TITO endpoint did not match the attested trial")
            self._bearer = endpoint["api_key"]
        except BaseException as error:
            try:
                await finish_before_teardown(remove_spec())
            except Exception as cleanup_error:
                error.add_note(
                    f"E2B launch spec cleanup failed: {type(cleanup_error).__name__}"
                )
            raise
        else:
            await finish_before_teardown(remove_spec())
        self.phase_timings["e2b_tito_ready_seconds"] = time.monotonic() - started
        return endpoint

    async def context_exhausted(self, environment) -> bool:
        del environment
        path = _STAGE_ROOT / "signal" / Path(SIDECAR_CONTEXT_OVERFLOW_PATH).name
        result = await self.ops._host_exec(
            shlex.join(
                ["sh", "-ec", 'test -f "$1" && ! test -L "$1"', "sh", str(path)]
            ),
            10,
        )
        return result.return_code == 0

    async def _publish_terminal(self, status: str, reason: str | None) -> None:
        if self._terminal:
            return
        await self._write(
            _STAGE_ROOT / "control" / "terminal.json",
            json.dumps({"status": status, "reason": reason}),
            once=True,
        )
        self._terminal = True

    async def abandon_if_open(self) -> None:
        if self._launched and not self._terminal:
            await self._publish_terminal("abandoned", "trial_ended_before_seal")
            await self._wait_for_artifact("COMPLETE", 5)

    async def terminalize(
        self, environment, *, status: str, reason: str | None = None
    ) -> None:
        del environment
        started = time.monotonic()
        await self._publish_terminal(status, reason)
        await self._wait_for_artifact(
            "COMPLETE", _SIDECAR_ARTIFACT_FINALIZATION_TIMEOUT_SECONDS
        )
        self.phase_timings["e2b_tito_seal_seconds"] = time.monotonic() - started

    async def retain_diagnostics(self) -> None:
        if not self._launched:
            return
        root = _STAGE_ROOT / "artifacts"
        logs = (Path(SIDECAR_STDOUT_PATH).name, Path(SIDECAR_STDERR_PATH).name)
        directories = [Path(SIDECAR_FAILURE_ROOT).name]
        if self._debug_enabled:
            directories.append(Path(SIDECAR_DEBUG_ROOT).name)
        command = (
            'for name in "$2" "$3"; do '
            'if test -s "$1/$name" && ! test -L "$1/$name"; then printf "%s\\n" "$name"; fi; '
            'done; root="$1"; shift 3; for name do '
            'if test -n "$(find "$root/$name" -type f -print -quit 2>/dev/null)"; then '
            'printf "%s\\n" "$name"; fi; done'
        )
        async with asyncio.timeout(30):
            available = set(
                (
                    await self._host(
                        "sh", "-ec", command, "sh", str(root), *logs, *directories
                    )
                ).splitlines()
            )
            for name in logs:
                if name in available:
                    with suppress(OSError, ValueError):
                        await self.ops._fetch_file_from_host(
                            str(root / name),
                            self.artifacts / name,
                            max_bytes=4 * 1024**2,
                        )
            for name in directories:
                if name in available:
                    await self.ops._fetch_dir_from_host(
                        str(root / name),
                        self.artifacts / name,
                        max_bytes=64 * 1024**2,
                    )

    def _stream(self, path: Path, timeout: int):
        return _e2b_stream(
            self.ops._sandbox.files, str(path), timeout=timeout, user="root"
        )

    async def artifact_reader(self, environment, timeout: int) -> ArtifactReader:
        del environment
        root = _STAGE_ROOT / "artifacts"
        check = (
            'test -d "$1" && ! test -L "$1" || exit 1; shift; '
            'for path do test -f "$path" && ! test -L "$path" || exit 1; done'
        )
        result = await self.ops._host_exec(
            shlex.join(
                [
                    "sh",
                    "-ec",
                    check,
                    "sh",
                    str(root),
                    *(str(root / Path(path).name) for path in sorted(_RECEIPT_FILES)),
                ]
            ),
            10,
        )
        if result.return_code != 0:
            raise RecoverableRolloutError(
                "The E2B TITO receipt has missing or unsafe files",
                reason="artifact_integrity",
            )
        return partial(self._receipt_stream, timeout=timeout)

    def _receipt_stream(self, path: str, *, timeout: int):
        if path not in _RECEIPT_FILES:
            raise ValueError("Only sealed TITO receipt files can be streamed")
        return self._stream(_STAGE_ROOT / "artifacts" / Path(path).name, timeout)
