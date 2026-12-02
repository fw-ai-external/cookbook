"""Prepare and pin isolated E2B templates before Harbor rollout fan-out."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from training.examples.harbor_rl.records import tree_sha256
from training.examples.harbor_rl.sandboxes.docker.compose_policy import (
    has_local_dockerfile,
    read_isolated_task_services,
)
from training.examples.harbor_rl.sandboxes.docker.tito import (
    prepare_docker_tito_image,
    validate_docker_tito_task,
)
from training.examples.harbor_rl.tito.sidecar import _atomic_write
from training.examples.harbor_rl.tito.trial import (
    _task_document,
    _task_local_path,
    _task_prebuilt_image,
    load_harbor_trial_config,
    task_config_from_row,
    task_name_from_row,
)
from training.utils.termination import run_in_thread

from . import template_build

_ROW_PIN = "_harbor_isolated_e2b"
_TAG = "isolated-v2"
_DIGEST_REFERENCE = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}")
_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_IMAGE_TAG = "harbor-tito-image:"
_MANIFEST_VERSION = 3


@dataclass(frozen=True, slots=True)
class E2BTemplateRecord:
    task_name: str
    template_name: str
    existed: bool
    build_id: str
    images: Mapping[str, tuple[str, str]]
    task_sha256: str
    verifier_template: str | None = None
    verifier_build_id: str | None = None


def _is_pinned_image(ref: Any) -> bool:
    return isinstance(ref, str) and bool(
        _IMAGE_ID.fullmatch(ref) or _DIGEST_REFERENCE.fullmatch(ref)
    )


def load_prepared_task_images(path: Path) -> dict[str, str]:
    """Load the caller's task-name to immutable Docker image mapping."""
    images = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(images, dict) or not images or any(
        not name or not _is_pinned_image(ref) for name, ref in images.items()
    ):
        raise ValueError("Prepared task images must map task names to immutable Docker images")
    return images


def load_e2b_manifest(path: str | Path) -> dict[str, E2BTemplateRecord]:
    document = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("format_version") != _MANIFEST_VERSION:
        raise ValueError(
            "Rebuild the isolated E2B manifest with prebuild_e2b_templates"
        )
    records = tuple(_decode_record(pin) for pin in document["templates"])
    by_name = {record.task_name: record for record in records}
    if len(by_name) != len(records):
        raise ValueError("E2B template manifest has duplicate tasks")
    return by_name


def _decode_record(pin: dict[str, Any]) -> E2BTemplateRecord:
    try:
        images = {
            name: (ref, image_id) for name, (ref, image_id) in pin["images"].items()
        }
        record = E2BTemplateRecord(**(pin | {"images": images}))
        valid_task = re.fullmatch(r"[0-9a-f]{64}", record.task_sha256)
        valid_images = {"main", "tito"} <= images.keys() and all(
            _IMAGE_ID.fullmatch(image_id)
            and ref == _IMAGE_TAG + image_id.removeprefix("sha256:")
            for ref, image_id in images.values()
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("Malformed E2B template pin") from None
    if not valid_images:
        raise ValueError("Malformed E2B template image pins")
    if not valid_task:
        raise ValueError("Malformed E2B task pin")
    return record


def bind_e2b_templates(
    rows: Sequence[dict[str, Any]], records: Sequence[E2BTemplateRecord]
) -> None:
    for row, record in zip(rows, records, strict=True):
        if task_name_from_row(row) != record.task_name:
            raise ValueError("E2B template was prepared for a different task")
        row[_ROW_PIN] = asdict(record)


def prepared_e2b_template(row: Mapping[str, Any]) -> E2BTemplateRecord | None:
    pin = row.get(_ROW_PIN)
    if pin is None:
        return None
    record = _decode_record(pin)
    if record.task_name != task_name_from_row(row):
        raise ValueError("E2B template was prepared for a different task")
    return record


def verify_e2b_task(record: E2BTemplateRecord, root: Path) -> None:
    if tree_sha256(root) != record.task_sha256:
        raise ValueError("The E2B task changed after preparation. Rebuild its template manifest.")


async def verify_e2b_template(record: E2BTemplateRecord) -> None:
    from e2b import AsyncTemplate

    pairs = [(record.template_name, record.build_id)]
    if (record.verifier_template is None) != (record.verifier_build_id is None):
        raise ValueError("E2B verifier template pin is incomplete")
    if record.verifier_template is not None:
        pairs.append((record.verifier_template, record.verifier_build_id))
    for ref, build_id in pairs:
        name, separator, tag = ref.partition(":")
        if not separator or not tag.startswith(_TAG + "-") or not build_id:
            raise ValueError("E2B requires an immutable isolated template tag")
        tags = await AsyncTemplate.get_tags(name)
        if not any(entry.tag == tag and entry.build_id == build_id for entry in tags):
            raise ValueError("The prepared E2B template tag is missing or changed")


def _docker(*args: str) -> str:
    result = subprocess.run(
        ["docker", *args], check=True, stdout=subprocess.PIPE, text=True
    )
    return result.stdout.strip()


def _prepared_images(
    main_image: str | None, services: Mapping[str, dict]
) -> dict[str, tuple[str, str]]:
    if not _is_pinned_image(main_image) or any(
        not _is_pinned_image(service.get("image")) for service in services.values()
    ):
        raise ValueError(
            "Isolated E2B preparation requires a prebuilt image ID or digest for each task service."
        )
    refs = {
        "main": main_image,
        "tito": prepare_docker_tito_image(),
        **{name: service["image"] for name, service in services.items()},
    }
    pinned = {}
    for name, ref in refs.items():
        if not ref:
            raise ValueError("E2B task image is missing")
        image_id, platform = _docker(
            "image", "inspect", "--format", "{{.Id}} {{.Os}}/{{.Architecture}}", "--", ref
        ).split()
        if not _IMAGE_ID.fullmatch(image_id) or platform != "linux/amd64":
            raise ValueError("E2B prebuild requires Linux amd64 Docker images")
        tag = _IMAGE_TAG + image_id.removeprefix("sha256:")
        _docker("image", "tag", image_id, tag)
        pinned[name] = (tag, image_id)
    return pinned


def _archive_images(
    images: Mapping[str, tuple[str, str]], directory: Path
) -> tuple[Path, str]:
    archive = directory / "images.tar.gz"
    tags = sorted({ref for ref, _ in images.values()})
    with subprocess.Popen(
        ["docker", "image", "save", *tags], stdout=subprocess.PIPE
    ) as save:
        assert save.stdout is not None
        with (
            archive.open("wb") as output,
            gzip.GzipFile(
                filename="", fileobj=output, mode="wb", mtime=0, compresslevel=1
            ) as compressed,
        ):
            shutil.copyfileobj(save.stdout, compressed)
        if save.wait() != 0:
            raise RuntimeError("Docker could not save the pinned E2B images")
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return archive.rename(directory / f"images-{digest}.tar.gz"), digest


def _template_name(role: str, identity: Any) -> str:
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return f"harbor-tito-{role}-{digest[:32]}"


def _resources(config, override) -> dict[str, int]:
    resources = {}
    for parameter, field in (
        ("cpu_count", "cpus"),
        ("memory_mb", "memory_mb"),
        ("min_free_disk_mb", "storage_mb"),
    ):
        value = getattr(override, f"override_{field}")
        if value is None:
            value = getattr(config, field)
        if value is not None:
            resources[parameter] = value
    return resources


async def _get_or_build(
    name: str,
    get_builder: Callable,
    resources: dict[str, int],
    timeout: float,
) -> tuple[str, str, bool]:
    from e2b import AsyncTemplate

    if await AsyncTemplate.exists(name):
        published = [
            entry
            for entry in await AsyncTemplate.get_tags(name)
            if entry.tag.startswith(_TAG + "-")
        ]
        if published:
            first = min(published, key=lambda entry: (entry.created_at, entry.tag))
            return f"{name}:{first.tag}", first.build_id, True
    identity = uuid4().hex[:16]
    staging = f"build-{identity}"
    tag = f"{_TAG}-{identity}"
    async with asyncio.timeout(timeout):
        with tempfile.TemporaryDirectory(prefix="harbor-e2b-template-") as directory:
            template = await get_builder(Path(directory))
            result = await AsyncTemplate.build(
                template, name=f"{name}:{staging}", **resources
            )
        # Publish the rollout tag only after the build has reached ready.
        published = await AsyncTemplate.assign_tags(f"{name}:{staging}", tag)
        if published.build_id != result.build_id or tag not in published.tags:
            raise RuntimeError("E2B template tag does not match its completed build")
        await AsyncTemplate.remove_tags(name, staging)
    return f"{name}:{tag}", result.build_id, False


async def prebuild_e2b_templates(
    task_rows: Sequence[Mapping[str, Any]],
    *,
    trials_dir: str | Path,
    trial_config: Any | None = None,
    prepared_task_images: Mapping[str, str] | None = None,
    max_concurrency: int = 8,
    timeout_seconds: float = 1_800.0,
) -> tuple[E2BTemplateRecord, ...]:
    """Build each distinct prepared image set once and record its provider pin."""
    from e2b import Template
    from harbor.models.task.config import TaskConfig
    from harbor.models.trial.config import EnvironmentConfig

    from .config import require_e2b_versions

    require_e2b_versions()
    if max_concurrency < 1 or timeout_seconds <= 0:
        raise ValueError("E2B template build limits must be positive")
    names = [task_name_from_row(row) for row in task_rows]
    if len(names) != len(set(names)):
        raise ValueError("E2B template prebuild requires unique task rows")
    if prepared_task_images is not None and not set(names) <= prepared_task_images.keys():
        raise ValueError("The prepared image manifest must cover all selected tasks")
    trial_config = load_harbor_trial_config(trial_config)
    override = EnvironmentConfig.model_validate(trial_config.get("environment") or {})
    semaphore = asyncio.Semaphore(max_concurrency)
    locks: dict[str, asyncio.Lock] = {}
    recipe_id = hashlib.sha256(Path(template_build.__file__).read_bytes()).hexdigest()

    async def prepare(row: Mapping[str, Any], task_name: str) -> E2BTemplateRecord:
        task = task_config_from_row(row)
        root = _task_local_path(task)
        if root is None:
            raise ValueError("Isolated E2B prebuild requires a resolved local task")
        context = root / "environment"
        tests = root / "tests"
        task_sha256 = await run_in_thread(tree_sha256, root)
        main_image = _task_prebuilt_image(task)
        if prepared_task_images is not None:
            image = prepared_task_images[task_name]
            if main_image is not None and main_image != image:
                raise ValueError("The manifest image differs from [environment].docker_image")
            main_image = image
        document = _task_document(task)
        separate = validate_docker_tito_task(
            document,
            trial_config,
            prebuilt_image=main_image,
            has_dockerfile=has_local_dockerfile(context),
            has_prepared_verifier=has_local_dockerfile(tests),
        )
        config = TaskConfig.model_validate(document)
        services = read_isolated_task_services(context)
        if separate:
            verifier = config.verifier.environment or config.environment
            if not has_local_dockerfile(tests):
                raise ValueError(
                    "A separate E2B verifier requires a prepared tests/Dockerfile"
                )
            if tests.is_symlink() or any(path.is_symlink() for path in tests.rglob("*")):
                raise ValueError("An E2B verifier build context cannot contain symlinks")
            verifier_recipe = Template(file_context_path=tests).from_dockerfile(
                str(tests / "Dockerfile")
            )
            # The provider recipe resolves FROM and includes the hashes of COPY inputs.
            verifier_identity = json.loads(Template.to_json(verifier_recipe))
            if not _DIGEST_REFERENCE.fullmatch(verifier_identity.get("fromImage", "")):
                raise ValueError(
                    "The E2B verifier Dockerfile base must be pinned by digest"
                )
        async with semaphore:
            images = await run_in_thread(_prepared_images, main_image, services)
            resources = _resources(config.environment, override)
            name = _template_name("agent", (recipe_id, images, resources))

            async def agent_builder(directory: Path):
                archive, digest = await run_in_thread(
                    _archive_images, images, directory
                )
                return template_build.docker_template(
                    archive,
                    (image_id for _, image_id in images.values()),
                    archive_sha256=digest,
                )

            async with locks.setdefault(name, asyncio.Lock()):
                template, build_id, existed = await _get_or_build(
                    name, agent_builder, resources, timeout_seconds
                )
            verifier_ref = verifier_build = None
            if separate:
                resources = _resources(verifier, override)
                name = _template_name("verifier", (verifier_identity, resources))

                async def verifier_builder(_directory: Path):
                    return verifier_recipe

                async with locks.setdefault(name, asyncio.Lock()):
                    verifier_ref, verifier_build, _ = await _get_or_build(
                        name, verifier_builder, resources, timeout_seconds
                    )
            if await run_in_thread(tree_sha256, root) != task_sha256:
                raise ValueError("The E2B task changed during preparation")
            return E2BTemplateRecord(
                task_name,
                template,
                existed,
                build_id,
                images,
                task_sha256,
                verifier_ref,
                verifier_build,
            )

    async with asyncio.TaskGroup() as group:
        results = [
            group.create_task(prepare(row, name))
            for row, name in zip(task_rows, names, strict=True)
        ]
    records = tuple(task.result() for task in results)
    output = Path(trials_dir)
    output.mkdir(parents=True, exist_ok=True)
    _atomic_write(
        output / "e2b-templates.json",
        json.dumps(
            {"format_version": _MANIFEST_VERSION, "templates": [asdict(record) for record in records]}
        ).encode(),
    )
    return records
