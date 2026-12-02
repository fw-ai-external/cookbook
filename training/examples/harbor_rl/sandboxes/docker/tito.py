"""Stage a trial-local TITO service on an isolated Docker Compose network."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import posixpath
import stat
import subprocess
import tempfile
import threading
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from functools import cache
from ipaddress import IPv4Address
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from training.examples.harbor_rl.tito.sidecar import (
    _SIDECAR_ARTIFACT_FINALIZATION_TIMEOUT_SECONDS,
    _SIDECAR_READY_TIMEOUT_SECONDS,
    SIDECAR_BIND_ADDRESS_ENV,
    SIDECAR_BUNDLE_ROOT,
    SIDECAR_CONTEXT_OVERFLOW_PATH,
    SIDECAR_FAILED_PATH,
    SIDECAR_LOG_ROOT,
    SIDECAR_PLUGINS_ROOT,
    SIDECAR_PORT_ENV,
    SIDECAR_ROOT,
    SIDECAR_SIGNAL_ROOT,
    _atomic_write,
)

from .compose_policy import validate_literal_environment

if TYPE_CHECKING:
    from collections.abc import Iterator

_SERVICE = "tito"
_PORT = 18790
_PRIVATE_BRIDGE_MODE = "com.docker.network.bridge.gateway_mode_ipv4"
_RUNTIME_BASE = (
    "python@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b"
)
# The trusted runtime needs LZMA to unpack the sidecar bundle.
SIDECAR_PYTHON = "/opt/fireworks-tito/bin/python"
_SIDECAR_PYTHON_INSTALL = r"""python3 -c 'import sys; assert sys.version_info >= (3, 10), sys.version'; \
 python3 -m venv /opt/fireworks-tito; \
 /opt/fireworks-tito/bin/python -m pip install --no-cache-dir \
   aiohttp==3.14.3 \
   httpx==0.28.1 \
   urllib3==2.7.0 \
   jinja2==3.1.6 \
   tokenizers==0.22.2 \
   transformers==5.10.4 \
   numpy==2.4.6; \
 /opt/fireworks-tito/bin/python -c 'import aiohttp, httpx, jinja2, numpy, tokenizers, transformers, urllib3'; \
 /opt/fireworks-tito/bin/python -c 'import lzma'; \
"""


_RUNTIME_DOCKERFILE = (
    f"FROM {_RUNTIME_BASE}\n"
    "ENV PYTHONDONTWRITEBYTECODE=1\n"
    f"RUN set -eu; {_SIDECAR_PYTHON_INSTALL}true\n"
)
_RUNTIME_IMAGE = (
    "fireworks-tito-runtime:"
    + hashlib.sha256(_RUNTIME_DOCKERFILE.encode()).hexdigest()[:16]
)
_READY_POLL_SECONDS = 0.1
_LIVENESS_POLL_SECONDS = 2.0
_RUNTIME_ENTRYPOINT = f"""
set -eu
while ! test -s /run/tito-input/spec.json; do sleep 0.1; done
export {SIDECAR_BIND_ADDRESS_ENV}="$(cat /run/tito-input/address)"
export {SIDECAR_PORT_ENV}={_PORT}
{SIDECAR_PYTHON} -m zipfile -e /run/tito-bundle.zip {SIDECAR_BUNDLE_ROOT}
export PYTHONPATH={SIDECAR_BUNDLE_ROOT}/python-sdk:{SIDECAR_BUNDLE_ROOT}/cookbook:{SIDECAR_PLUGINS_ROOT}
exec {SIDECAR_PYTHON} -m training.examples.harbor_rl.tito.sidecar serve \
    --spec /run/tito-input/spec.json \
    --endpoint {SIDECAR_LOG_ROOT}/endpoint.json \
    --terminal /run/tito-control/terminal.json \
    >{SIDECAR_LOG_ROOT}/sidecar.stdout 2>{SIDECAR_LOG_ROOT}/sidecar.stderr
"""


def validate_docker_tito_task(
    document: Mapping[str, Any] | None,
    template: Mapping[str, Any],
    *,
    prebuilt_image: str | None,
    has_dockerfile: bool,
    has_prepared_verifier: bool = False,
) -> bool:
    if document is None or document.get("steps"):
        raise ValueError(
            "Isolated Docker TITO currently requires a local single-step task"
        )
    if not prebuilt_image and not has_dockerfile:
        raise ValueError(
            "Isolated Docker TITO requires a prepared image or task Dockerfile"
        )
    verifier = document.get("verifier") or {}
    requested_outputs = (
        *(document.get("artifacts") or ()),
        *(template.get("artifacts") or ()),
        *(verifier.get("collect") or ()),
    )
    if any(
        isinstance(entry, Mapping) and entry.get("service") == _SERVICE
        for entry in requested_outputs
    ):
        raise ValueError(
            "Task hooks and artifacts cannot address the trusted TITO service"
        )
    verifier_environment = verifier.get("environment") or {}
    separate_verifier = (
        bool(verifier_environment) or verifier.get("environment_mode") == "separate"
    )
    if separate_verifier and (
        verifier.get("network_mode") != "no-network"
        or not (has_prepared_verifier or verifier_environment.get("docker_image"))
        or verifier_environment.get("allowed_hosts")
        or verifier_environment.get("network_mode") not in {None, "no-network"}
    ):
        raise ValueError(
            "Isolated Docker TITO requires a prebuilt offline verifier environment"
        )
    override_fields = (
        "mounts",
        "mounts_json",
        "extra_docker_compose",
        "extra_allowed_hosts",
        "kwargs",
    )
    if any(verifier_environment.get(field) for field in override_fields):
        raise ValueError(
            "Isolated Docker TITO does not accept verifier runtime overrides"
        )
    validate_literal_environment(verifier_environment.get("env", {}))
    for role in ("environment", "agent", "verifier"):
        policy = document.get(role) or {}
        if policy.get("allowed_hosts") or policy.get("network_mode") not in {
            None,
            "no-network",
        }:
            raise ValueError(f"Isolated Docker TITO requires an offline {role} policy")
        overrides = template.get(role) or {}
        validate_literal_environment(policy.get("env", {}))
        validate_literal_environment(overrides.get("env", {}))
        if any(policy.get(field) or overrides.get(field) for field in override_fields):
            raise ValueError(
                f"Isolated Docker TITO does not accept {role} runtime overrides"
            )

    return separate_verifier


_runtime_image_lock = threading.Lock()


def prepare_docker_tito_image() -> str:
    """Build the trusted runtime once, independently of any task image."""
    with _runtime_image_lock:
        return _prepare_runtime_image()


@cache
def _prepare_runtime_image() -> str:

    inspected = subprocess.run(
        ["docker", "image", "inspect", _RUNTIME_IMAGE],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if inspected.returncode:
        subprocess.run(
            [
                "docker",
                "build",
                "--pull=false",
                "--quiet",
                "--tag",
                _RUNTIME_IMAGE,
                "-",
            ],
            input=_RUNTIME_DOCKERFILE,
            text=True,
            stdout=subprocess.DEVNULL,
            check=True,
        )
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", _RUNTIME_IMAGE],
        text=True,
    ).strip()
    if not image_id.startswith("sha256:"):
        raise RuntimeError("Docker did not return an immutable TITO runtime image ID")
    return image_id


async def _docker_output(*args: str) -> bytes:
    process = await asyncio.create_subprocess_exec(
        "docker", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        output, _ = await process.communicate()
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
            await process.communicate()
    if process.returncode:
        raise RuntimeError("Could not verify the Docker TITO isolation")
    return output


def _require_restricted_host_config(
    host: Mapping[str, Any], *, extra_hosts: tuple[str, ...] = ()
) -> None:
    if (
        host["Privileged"]
        or host["PortBindings"]
        or host.get("PublishAllPorts")
        or host.get("CapAdd")
        or host.get("PidMode")
        or host.get("Devices")
        or host.get("DeviceRequests")
        or host.get("VolumesFrom")
        or {entry.replace("=", ":", 1) for entry in host.get("ExtraHosts") or ()}
        != set(extra_hosts)
        or host.get("IpcMode") == "host"
        or host.get("UTSMode")
        or host.get("UsernsMode") == "host"
    ):
        raise RuntimeError("Docker TITO trial container has unsafe host settings")


def _has_regular_file(path: Path) -> bool:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise RuntimeError("Docker TITO wrote an invalid runtime file")
    return True


def _read_runtime_json(path: Path) -> Any:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, encoding="utf-8") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise RuntimeError("Docker TITO wrote an invalid JSON file")
        return json.load(stream)


def _bind(source: Path, target: str, *, read_only: bool = True) -> dict[str, Any]:
    return {
        "type": "bind",
        "source": str(source),
        "target": target,
        "read_only": read_only,
        "bind": {"create_host_path": False},
    }


def build_isolated_tito_compose(
    *,
    root: Path,
    bundle: Path,
    image: str,
    tito_user: str,
    task_services: Mapping[str, dict[str, Any]],
    build_task_image: bool = False,
) -> dict[str, Any]:
    """Build the same secret-free overlay for the local host or an owned VM."""

    return {
        "services": {
            **task_services,
            "main": {
                "networks": ["default"],
                "cap_drop": ["NET_RAW"],
                "dns": ["192.0.2.1"],
                **(
                    {"build": {"network": "none", "pull": False}}
                    if build_task_image
                    else {"pull_policy": "never"}
                ),
            },
            _SERVICE: {
                "image": image,
                "pull_policy": "never",
                "entrypoint": ["/bin/sh", "-c", _RUNTIME_ENTRYPOINT],
                "command": [],
                "networks": ["default", "tito-egress"],
                "user": tito_user,
                "read_only": True,
                # The ABI3 extension is loaded from the extracted bundle.
                "tmpfs": ["/tmp", f"{SIDECAR_ROOT}:exec,nosuid,nodev"],
                "cap_drop": ["ALL"],
                "security_opt": ["no-new-privileges:true"],
                "sysctls": {"net.ipv4.ip_forward": "0"},
                "restart": "no",
                "healthcheck": {
                    "test": [
                        "CMD-SHELL",
                        f"test -x {SIDECAR_PYTHON} && test -r /run/tito-bundle.zip && test -w {SIDECAR_LOG_ROOT}",
                    ],
                    "interval": "1s",
                    "timeout": "2s",
                    "retries": 3,
                },
                "volumes": [
                    _bind(bundle, "/run/tito-bundle.zip"),
                    _bind(root / "input", "/run/tito-input"),
                    _bind(root / "control", "/run/tito-control"),
                    _bind(root / "artifacts", SIDECAR_LOG_ROOT, read_only=False),
                    _bind(root / "signal", SIDECAR_SIGNAL_ROOT, read_only=False),
                ],
            },
        },
        "networks": {
            "default": {
                "driver": "bridge",
                "internal": True,
                "enable_ipv6": False,
                "driver_opts": {_PRIVATE_BRIDGE_MODE: "isolated"},
            },
            "tito-egress": {"driver": "bridge", "enable_ipv6": False},
        },
    }


def tito_project_container_ids(
    stdout: str | None, task_services: Mapping[str, Any]
) -> list[str]:
    containers = (stdout or "").splitlines()
    if len(containers) != len(task_services) + 2 or not all(
        len(item) in {12, 64} and all(char in "0123456789abcdef" for char in item)
        for item in containers
    ):
        raise RuntimeError("Docker did not identify the isolated task and TITO service")
    return containers


DOCKER_TITO_INSPECT_FORMAT = (
    '{"id":{{json .Id}},"image":{{json .Image}},"labels":{{json .Config.Labels}},"host":{{json .HostConfig}},'
    '"mounts":{{json .Mounts}},"networks":{{json .NetworkSettings.Networks}}}'
)


def read_tito_project_services(
    output: bytes | str, task_services: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Require precisely one inspected container for each declared service."""

    inspections = [json.loads(line) for line in output.splitlines()]
    by_service = {
        item["labels"]["com.docker.compose.service"]: item for item in inspections
    }
    if len(by_service) != len(inspections) or set(by_service) != {
        "main",
        _SERVICE,
        *task_services,
    }:
        raise RuntimeError("Docker did not identify the isolated task and TITO service")
    return by_service


def tito_network_names(services: Mapping[str, Any]) -> tuple[str, str]:
    project = services["main"]["labels"]["com.docker.compose.project"]
    return f"{project}_default", f"{project}_tito-egress"


def attest_tito_project(
    by_service: Mapping[str, Any],
    network_rows: list[dict[str, Any]],
    *,
    root: Path,
    image: str,
    task_services: Mapping[str, Any],
    tito_hosts: tuple[str, ...] = (),
) -> tuple[str, str]:
    """Return the trusted service's container ID and verified listener IP."""

    stage_root = PurePosixPath(posixpath.normpath(root))
    if not stage_root.is_absolute():
        raise RuntimeError("Docker TITO requires an absolute staging path")
    bridges = {network["Name"]: network for network in network_rows}
    main = by_service["main"]
    sidecar = by_service[_SERVICE]
    project = main["labels"]["com.docker.compose.project"]
    private = f"{project}_default"
    egress = f"{project}_tito-egress"
    if any(
        container["labels"]["com.docker.compose.project"] != project
        for container in by_service.values()
    ) or set(sidecar["networks"]) != {private, egress}:
        raise RuntimeError("Unexpected Docker networks on the task or TITO sidecar")
    bridge_members = {sidecar["id"]}
    for name, container in by_service.items():
        if name == _SERVICE:
            continue
        host = container["host"]
        _require_restricted_host_config(host)
        dropped = {cap.removeprefix("CAP_") for cap in host.get("CapDrop") or ()}
        if "NET_RAW" not in dropped:
            raise RuntimeError("Docker did not enforce task capabilities")
        if task_services.get(name, {}).get("network_mode") == "service:main":
            if (
                container["networks"]
                or host.get("NetworkMode") != f"container:{main['id']}"
            ):
                raise RuntimeError(
                    "Docker task companion did not join the main namespace"
                )
        else:
            if set(container["networks"]) != {private} or host.get("Dns") != [
                "192.0.2.1"
            ]:
                raise RuntimeError("Docker did not enforce task networking and DNS")
            bridge_members.add(container["id"])
        if name != "main" and container["mounts"]:
            raise RuntimeError("Docker task peers cannot add mounts")
        for mount in container["mounts"]:
            source = PurePosixPath(posixpath.normpath(mount["Source"]))
            if (
                not source.is_absolute()
                or source.name in {"docker.sock", "containerd.sock", "podman.sock"}
                or source.is_relative_to(stage_root)
                or stage_root.is_relative_to(source)
            ):
                raise RuntimeError("Docker task has an unsafe bind mount")
    private_bridge = bridges[private]
    if (
        not private_bridge["Internal"]
        or private_bridge["EnableIPv6"]
        or private_bridge["Options"].get(_PRIVATE_BRIDGE_MODE) != "isolated"
        or set(private_bridge["Containers"]) != bridge_members
        or set(bridges[egress]["Containers"]) != {sidecar["id"]}
    ):
        raise RuntimeError("Docker did not enforce the isolated task bridge")
    _require_restricted_host_config(sidecar["host"], extra_hosts=tito_hosts)
    if (
        sidecar["image"] != image
        or not sidecar["host"]["ReadonlyRootfs"]
        or (sidecar["host"].get("Sysctls") or {}).get("net.ipv4.ip_forward") != "0"
        or "ALL" not in (sidecar["host"].get("CapDrop") or ())
        or "no-new-privileges:true" not in (sidecar["host"].get("SecurityOpt") or ())
    ):
        raise RuntimeError("Docker did not enforce the trusted TITO runtime settings")
    return sidecar["id"], str(IPv4Address(sidecar["networks"][private]["IPAddress"]))


@dataclass
class DockerTitoStage:
    """Runner-owned per-trial files mounted only in the trusted service."""

    root: Path
    image: str
    separate_verifier: bool = False
    task_services: dict[str, dict[str, Any]] = field(default_factory=dict)
    build_task_image: bool = False
    environment_import_path = "training.examples.harbor_rl.sandboxes.docker.isolated:IsolatedTitoDockerEnvironment"
    _container_id: str | None = field(default=None, init=False)
    _launch_spec: str | None = field(default=None, init=False, repr=False)

    @property
    def overlay(self) -> Path:
        return self.root / "compose.json"

    @property
    def verifier_overlay(self) -> Path:
        return self.root / "verifier.json"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    def _compose(self, bundle: Path) -> dict[str, Any]:
        return build_isolated_tito_compose(
            root=self.root,
            bundle=bundle,
            image=self.image,
            tito_user=f"{os.getuid()}:{os.getgid()}",
            task_services=self.task_services,
            build_task_image=self.build_task_image,
        )

    async def _verified_address(self, environment: Any) -> str:
        services = await environment._run_docker_compose_command(["ps", "-q", "-a"])
        containers = tito_project_container_ids(services.stdout, self.task_services)
        return await self._verified_container_address(containers)

    async def _verified_container_address(self, containers: list[str]) -> str:
        output = await _docker_output(
            "inspect", "--format", DOCKER_TITO_INSPECT_FORMAT, *containers
        )
        by_service = read_tito_project_services(output, self.task_services)
        for mount in by_service["main"]["mounts"]:
            source = Path(mount["Source"])
            if source.is_absolute():
                mount["Source"] = str(source.resolve())
        networks = json.loads(
            await _docker_output("network", "inspect", *tito_network_names(by_service))
        )
        self._container_id, address = attest_tito_project(
            by_service,
            networks,
            root=self.root,
            image=self.image,
            task_services=self.task_services,
        )
        return address

    def bind_launch_spec(self, launch_spec: str) -> None:
        self._launch_spec = launch_spec

    async def open(
        self, environment: Any, *, timeout: float = _SIDECAR_READY_TIMEOUT_SECONDS
    ) -> dict[str, str]:
        """Publish the credential only after verifying the live isolation boundary."""

        launch_spec = self._launch_spec
        self._launch_spec = None
        if launch_spec is None:
            raise RuntimeError(
                "No launch spec is bound to this isolated Docker trajectory"
            )
        trajectory_id = json.loads(launch_spec).get("trajectory_id")
        if not isinstance(trajectory_id, str) or not trajectory_id:
            raise ValueError("Isolated Docker TITO requires a trajectory ID")
        address = await self._verified_address(environment)
        _atomic_write(self.root / "input" / "address", address.encode())
        spec = self.root / "input" / "spec.json"
        _atomic_write(spec, launch_spec.encode())
        try:
            endpoint_path = self.artifacts / "endpoint.json"
            await self._wait_for_file(endpoint_path, timeout)
            endpoint = _read_runtime_json(endpoint_path)
            expected_url = (
                f"http://{address}:{_PORT}/trajectories/{endpoint['trajectory_id']}/v1"
            )
            if (
                endpoint["openai_base_url"] != expected_url
                or not endpoint["api_key"]
                or endpoint["trajectory_id"] != trajectory_id
            ):
                raise RuntimeError("TITO did not bind to the isolated Docker network")
            return endpoint
        finally:
            spec.unlink(missing_ok=True)

    def issued_bearer(self) -> str:
        try:
            endpoint = _read_runtime_json(self.artifacts / "endpoint.json")
        except FileNotFoundError:
            return ""
        return str(endpoint["api_key"])

    async def context_exhausted(self, environment: Any) -> bool:
        del environment
        return _has_regular_file(
            self.root / "signal" / Path(SIDECAR_CONTEXT_OVERFLOW_PATH).name
        )

    async def _wait_for_file(self, path: Path, timeout: float) -> None:
        loop = asyncio.get_running_loop()
        next_check = loop.time() + _LIVENESS_POLL_SECONDS
        async with asyncio.timeout(timeout):
            while not _has_regular_file(path):
                if _has_regular_file(self.artifacts / Path(SIDECAR_FAILED_PATH).name):
                    raise RuntimeError(
                        "Trusted Docker TITO service exited before completing its work"
                    )
                if self._container_id is not None and loop.time() >= next_check:
                    running = await _docker_output(
                        "inspect", "--format", "{{.State.Running}}", self._container_id
                    )
                    if running.strip() != b"true" and not _has_regular_file(path):
                        raise RuntimeError(
                            "Trusted Docker TITO service is no longer running"
                        )
                    next_check = loop.time() + _LIVENESS_POLL_SECONDS
                await asyncio.sleep(_READY_POLL_SECONDS)

    def publish_terminal(self, status: str, reason: str | None) -> None:
        if status not in {"completed", "failed", "abandoned"}:
            raise ValueError("Invalid TITO terminal status")
        terminal = self.root / "control" / "terminal.json"
        if not terminal.exists():
            _atomic_write(
                terminal, json.dumps({"status": status, "reason": reason}).encode()
            )

    def abandon_if_open(self) -> None:
        if (self.artifacts / "endpoint.json").is_file() and not (
            self.artifacts / "COMPLETE"
        ).is_file():
            self.publish_terminal("abandoned", "trial_ended_before_seal")

    async def terminalize(
        self,
        environment: Any,
        *,
        status: str,
        reason: str | None = None,
        timeout: float = _SIDECAR_ARTIFACT_FINALIZATION_TIMEOUT_SECONDS,
    ) -> None:
        """Seal the trusted service before Harbor executes the verifier."""

        del environment
        self.publish_terminal(status, reason)
        await self._wait_for_file(self.artifacts / "COMPLETE", timeout)


@contextmanager
def stage_docker_tito(
    bundle: Path,
    image: str,
    *,
    separate_verifier: bool = False,
    task_services: dict[str, dict[str, Any]] | None = None,
    build_task_image: bool = False,
) -> Iterator[DockerTitoStage]:
    """Create private per-trial paths and write the secret-free Compose overlay."""

    with tempfile.TemporaryDirectory(prefix="harbor-docker-tito-") as directory:
        stage = DockerTitoStage(
            Path(directory).resolve(),
            image,
            separate_verifier=separate_verifier,
            task_services=task_services or {},
            build_task_image=build_task_image,
        )
        for subdirectory in ("input", "control", "artifacts", "signal"):
            (stage.root / subdirectory).mkdir(mode=0o700)
        _atomic_write(
            stage.overlay, json.dumps(stage._compose(bundle.resolve())).encode()
        )
        if separate_verifier:
            _atomic_write(
                stage.verifier_overlay,
                b'{"services":{"main":{"network_mode":"none","cap_drop":["NET_RAW"]}}}',
            )
        yield stage
