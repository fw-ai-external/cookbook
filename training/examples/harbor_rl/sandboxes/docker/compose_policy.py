"""Build the task-owned part of an isolated Docker Compose project."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

_COMPOSE_NAMES = ("docker-compose.yaml", "docker-compose.yml")
_SERVICE_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
_INTERPOLATION = re.compile(r"(?<!\$)(?:\$\$)*\$(?:\{|[a-zA-Z_])")
_SERVICE_FIELDS = {
    "build",
    "command",
    "entrypoint",
    "environment",
    "image",
    "network_mode",
    "networks",
    "user",
    "working_dir",
}


def _literal(value: Any) -> bool:
    return isinstance(value, str) and _INTERPOLATION.search(value) is None


def validate_literal_environment(environment: Any) -> None:
    if environment is None:
        return
    # Harbor expands braced values in env tables before the Compose boundary.
    if not isinstance(environment, dict) or any(
        not isinstance(key, str) or not _literal(value) or "${" in value
        for key, value in environment.items()
    ):
        raise ValueError("Isolated Docker TITO requires literal environment values")


def _validate_command(command: Any) -> bool:
    return _literal(command) or (
        isinstance(command, list) and all(_literal(arg) for arg in command)
    )


def has_local_dockerfile(environment_dir: Path) -> bool:
    dockerfile = environment_dir / "Dockerfile"
    if dockerfile.is_symlink() and not dockerfile.resolve().is_relative_to(
        environment_dir.resolve()
    ):
        raise ValueError("Isolated Docker TITO requires a Dockerfile inside the task")
    return dockerfile.is_file()


def reject_task_dotenv(environment_dir: Path) -> None:
    dotenv = environment_dir / ".env"
    if dotenv.exists() or dotenv.is_symlink():
        raise ValueError("Isolated Docker TITO does not load task dotenv files")


def read_isolated_task_services(environment_dir: Path) -> dict[str, dict[str, Any]]:
    """Read just the declarative service shapes the isolated adapter owns."""

    reject_task_dotenv(environment_dir)
    compose_paths = [
        environment_dir / name
        for name in _COMPOSE_NAMES
        if (environment_dir / name).exists() or (environment_dir / name).is_symlink()
    ]
    if not compose_paths:
        return {}
    if (
        len(compose_paths) != 1
        or not compose_paths[0].is_file()
        or not compose_paths[0].resolve().is_relative_to(environment_dir.resolve())
    ):
        raise ValueError("Isolated Docker TITO expects one task Compose file")

    try:
        document = yaml.safe_load(compose_paths[0].read_text(encoding="utf-8"))
    except yaml.YAMLError:
        # PyYAML includes source values in its diagnostics.
        raise ValueError("Invalid isolated task Compose YAML") from None
    if not isinstance(document, dict) or set(document) != {"services"}:
        raise ValueError("Isolated task Compose accepts only a services section")
    services = document["services"]
    if not isinstance(services, dict) or not services:
        raise ValueError("Isolated task Compose requires declared services")

    isolated = {}
    for name, service in services.items():
        if (
            not isinstance(name, str)
            or not _SERVICE_NAME.fullmatch(name)
            or name in {"main", "tito"}
            or not isinstance(service, dict)
            or set(service) - _SERVICE_FIELDS
        ):
            raise ValueError("Unsupported isolated task Compose service definition")
        if ("image" in service) == ("build" in service):
            raise ValueError("Isolated task service requires one image or local build")

        if "image" in service:
            if not _literal(service["image"]) or not service["image"]:
                raise ValueError("Isolated task service requires a literal image")
            image = {"image": service["image"], "pull_policy": "never"}
        else:
            if service["build"] not in (".", {"context": "."}):
                raise ValueError("Isolated task service requires a local build context")
            if not has_local_dockerfile(environment_dir):
                raise ValueError("Isolated task service requires a local Dockerfile")
            image = {
                "build": {
                    "context": str(environment_dir.resolve()),
                    "network": "none",
                    "pull": False,
                },
                "pull_policy": "build",
            }

        network_mode = service.get("network_mode")
        if network_mode == "service:main" and "networks" not in service:
            network = {"network_mode": network_mode}
        elif "network_mode" not in service and service.get("networks", ["default"]) == [
            "default"
        ]:
            network = {"networks": ["default"], "dns": ["192.0.2.1"]}
        else:
            raise ValueError("Isolated task service requires the private task network")

        settings = {}
        for key in ("command", "entrypoint", "user", "working_dir", "environment"):
            if key not in service:
                continue
            value = service[key]
            if key == "environment":
                validate_literal_environment(value)
            elif not (
                _validate_command(value)
                if key in {"command", "entrypoint"}
                else _literal(value)
            ):
                raise ValueError("Unsupported isolated task Compose service value")
            settings[key] = value
        isolated[name] = {
            **image,
            **network,
            **settings,
            "cap_drop": ["NET_RAW"],
            "restart": "no",
        }
    return isolated
