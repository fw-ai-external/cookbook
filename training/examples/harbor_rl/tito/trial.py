"""Harness-neutral adapter from TITO rollouts to Harbor tasks and trials."""

from __future__ import annotations

import asyncio
import copy
import importlib
import json
import logging
import math
import re
import shutil
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import yaml

from training.examples.harbor_rl.sandboxes._files import CHUNK_BYTES
from training.examples.harbor_rl.tito._cleanup import finish_before_teardown
from training.examples.harbor_rl.sandboxes.docker.tito import (
    DockerTitoStage,
    prepare_docker_tito_image,
    stage_docker_tito,
    validate_docker_tito_task,
)
from training.examples.harbor_rl.sandboxes.e2b.config import ENVIRONMENT_IMPORT_PATH
from training.examples.harbor_rl.sandboxes.e2b.failures import (
    E2B_RETRY_EXCEPTION_MODULES,
    E2B_SANDBOX_LOSS_ERRORS,
    _is_retryable_e2b_sidecar_readiness_timeout,
    _is_retryable_e2b_stream_open_timeout,
)
from training.examples.harbor_rl.tito._artifact_io import (
    ArtifactProcessPool,
    run_artifact_task,
)
from training.examples.harbor_rl.tito._artifact_transfer import (
    MAX_MANIFEST_BYTES,
    artifact_transfer_slots,
    collect_trajectory,
    decode_artifact,
    read_manifest,
    retain_receipt,
    withdraw_receipt,
)
from training.examples.harbor_rl.tito.sidecar import (
    SIDECAR_ARTIFACT_MANIFEST_PATH,
    SIDECAR_ARTIFACT_PATH,
    SIDECAR_STDERR_PATH,
    SIDECAR_STDOUT_PATH,
)
from training.utils.errors import UserConfigError
from training.utils.rl import trial_events
from training.utils.rl.async_rl.errors import (
    DiscardTrajectoryError,
    InfrastructureTrajectoryDiscardError,
    RecoverableRolloutError,
    trajectory_discard_error,
)
from training.utils.termination import run_in_thread

if TYPE_CHECKING:
    from fireworks.training.sdk import TITOTrajectoryArtifact
    from training.examples.harbor_rl.tito.backend import HarborTrialBackend
    from training.examples.harbor_rl.sandboxes.e2b.templates import E2BTemplateRecord
    from training.examples.harbor_rl.sandboxes.e2b.tito import E2BTitoStage
    from training.utils.rl.rollout import RolloutRun

HARBOR_TASK_CONFIG_KEY = "harbor_task_config"
_E2B_FINALIZATION_SLACK_SECONDS = 180
DEFAULT_HARNESS_TOOL_TIMEOUT_SECONDS = 900
DEFAULT_HARBOR_RETRYABLE_EXCEPTIONS = frozenset(
    {
        "EnvironmentStartTimeoutError",
        "ApiOverloadedError",
        "ApiInternalServerError",
        "ApiConnectionClosedError",
        "ApiRateLimitError",
        "ApiResponseStalledError",
        "UnknownApiError",
        # Provider stream breaks (e2b exec/download transports) are transient
        # by construction; the retry runs a fresh trial with a fresh sandbox.
        "ProtocolError",
        "LocalProtocolError",
        "RemoteProtocolError",
    }
)

logger = logging.getLogger(__name__)
_LOG_ARTIFACT_DESTINATION = Path("tito/logs")


def validate_harbor_retry_exceptions(names: Any) -> frozenset[str]:
    """Validate the pinned Harbor set plus observed provider-create types."""

    normalized = frozenset(str(name) for name in names)
    if not normalized or "" in normalized:
        raise ValueError("Harbor retry include_exceptions must not be empty")
    missing_required = sorted(DEFAULT_HARBOR_RETRYABLE_EXCEPTIONS - normalized)
    if missing_required:
        raise ValueError(
            "Harbor retry include_exceptions is missing required exception types: "
            + ", ".join(missing_required)
        )

    # Harbor exposes the base retry contract as serialized exception names on a
    # trial result rather than importable classes. Extra provider-create errors
    # are accepted only when their installed dependency exports the type.
    known = set(DEFAULT_HARBOR_RETRYABLE_EXCEPTIONS)
    for module_name in (
        "harbor.trial.errors",
        "harbor.agents.installed.base",
        *E2B_RETRY_EXCEPTION_MODULES,
        "httpcore",
    ):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        known.update(
            name for name, value in vars(module).items() if isinstance(value, type)
        )
    missing = sorted(normalized - known)
    if missing:
        raise ValueError(
            "Harbor retry include_exceptions contains unknown exception types: "
            + ", ".join(missing)
        )
    return normalized


def _raise_trial_execution_failure(
    stage: str,
    error: BaseException,
    retry_include_exceptions: frozenset[str],
) -> None:
    detail = type(error).__name__
    if type(error).__name__ in retry_include_exceptions:
        raise RecoverableRolloutError(
            f"Harbor failed {stage} with a retryable error: {detail}"
        ) from None
    raise RuntimeError(
        f"Harbor failed {stage} with a non-retryable error: {detail}"
    ) from None


def _redact_trial_artifacts(
    trial_path: Path, *credentials: str, reject: str | None = None
) -> bool:
    """Scrub credentials and report whether a forbidden credential was present."""
    if not trial_path.exists():
        return False
    keys = tuple(dict.fromkeys(credential for credential in credentials if credential))
    if not keys:
        return False
    encoded_keys = tuple(key.encode("utf-8") for key in keys)
    forbidden = reject.encode("utf-8") if reject else None
    exposed = False
    for path in sorted(trial_path.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        encoded = path.read_bytes()
        if forbidden is not None and forbidden in encoded:
            exposed = True
        if not any(key in encoded for key in encoded_keys):
            continue
        try:
            decoded = encoded.decode("utf-8")
        except UnicodeDecodeError:
            # Generated evidence containing a credential but not safely
            # rewritable as text is unsafe to retain.
            path.unlink()
            continue
        for key in keys:
            decoded = decoded.replace(key, "<redacted>")
        with tempfile.TemporaryDirectory(prefix=".tito-redacting-", dir=path.parent) as staging:
            temporary = Path(staging) / "artifact"
            temporary.write_text(decoded, encoding="utf-8")
            temporary.chmod(path.stat().st_mode & 0o777)
            temporary.replace(path)
    remaining = []
    for path in trial_path.rglob("*"):
        if not path.is_symlink() and path.is_file():
            encoded = path.read_bytes()
            if any(key in encoded for key in encoded_keys):
                remaining.append(str(path))
    if remaining:
        # Delete only the generated trial evidence in scope; retaining a live
        # credential is not an acceptable debug fallback.
        shutil.rmtree(trial_path)
        raise RuntimeError(
            "could not scrub the TITO sidecar inference credential from trial artifacts: "
            + ", ".join(remaining)
        )
    return exposed


def _validate_tool_timeout_below_trial(
    trial: Any,
    *,
    tool_timeout_seconds: int,
) -> None:
    """Fail before agent execution when a local tool can consume the trial cap."""

    missing = object()
    outer_timeout = getattr(trial, "_agent_timeout_sec", missing)
    if outer_timeout is missing:
        # Harbor is deliberately pinned, so a lifecycle-field change must be
        # characterized instead of silently weakening process-tree cleanup.
        raise RuntimeError(
            "pinned Harbor no longer exposes its resolved agent timeout; "
            "re-characterize the harness timeout contract"
        )
    if outer_timeout is not None and tool_timeout_seconds >= float(outer_timeout):
        raise ValueError(
            "TITO Harbor tool timeout must be below the resolved outer agent "
            f"timeout ({tool_timeout_seconds}s >= {float(outer_timeout):g}s)"
        )


def _require_harbor() -> Any:
    if sys.version_info < (3, 12):
        raise RuntimeError("Harbor RL requires Python 3.12 or newer")
    try:
        # lazy: Harbor is an example-only dependency installed by the user.
        import harbor
    except ImportError as exc:
        raise RuntimeError(
            "Harbor RL dependencies are missing; install the production-pinned "
            "`harbor==0.21.0`"
        ) from exc
    return harbor


def _split_dataset_spec(dataset: str) -> tuple[str, str | None]:
    name, separator, version = dataset.rpartition("@")
    if separator and name and version:
        return name, version
    return dataset, None


async def load_harbor_rows_async(
    dataset: str | Path,
    *,
    registry_path: str | Path | None = None,
    task_names: list[str] | None = None,
    n_tasks: int | None = None,
) -> list[dict[str, Any]]:
    """Resolve a Harbor task directory or registry dataset into rollout rows."""

    harbor = _require_harbor()
    candidate = Path(dataset).expanduser()
    cached_candidate = Path.home() / ".cache" / "harbor" / "tasks" / str(dataset)
    if not candidate.exists() and cached_candidate.exists():
        candidate = cached_candidate

    if candidate.is_dir() and (candidate / "task.toml").is_file():
        task_configs = [harbor.TrialTaskConfig(path=candidate.resolve())]
        return [_task_config_to_row(config) for config in task_configs]

    if candidate.is_dir():
        dataset_config = harbor.DatasetConfig(
            path=candidate.resolve(),
            task_names=task_names,
            n_tasks=n_tasks,
        )
    else:
        name, version = _split_dataset_spec(str(dataset))
        dataset_config = harbor.DatasetConfig(
            name=name,
            version=version,
            registry_path=Path(registry_path) if registry_path else None,
            task_names=task_names,
            n_tasks=n_tasks,
        )

    task_configs = await dataset_config.get_task_configs()
    rows = [_task_config_to_row(config) for config in task_configs]
    if task_names is None:
        return rows
    if len(task_names) != len(set(task_names)):
        raise ValueError("Harbor task names must be unique")
    rows_by_name = {str(row["task_name"]): row for row in rows}
    missing = [name for name in task_names if name not in rows_by_name]
    if missing:
        raise ValueError(f"Harbor dataset is missing requested tasks: {missing}")
    return [rows_by_name[name] for name in task_names]


def load_harbor_rows(
    dataset: str | Path,
    *,
    registry_path: str | Path | None = None,
    task_names: list[str] | None = None,
    n_tasks: int | None = None,
) -> list[dict[str, Any]]:
    """Synchronous entry point used by the example training script."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            load_harbor_rows_async(
                dataset,
                registry_path=registry_path,
                task_names=task_names,
                n_tasks=n_tasks,
            )
        )
    raise RuntimeError("Use `await load_harbor_rows_async(...)` inside an event loop")


def _task_config_to_row(task_config: Any) -> dict[str, Any]:
    task_id = task_config.get_task_id()
    return {
        "task_name": task_id.get_name(),
        HARBOR_TASK_CONFIG_KEY: task_config.model_dump(mode="json"),
    }


def task_config_from_row(row: Mapping[str, Any]) -> Any:
    """Rehydrate Harbor's full task source rather than a reduced task shape."""

    harbor = _require_harbor()
    value = row.get(HARBOR_TASK_CONFIG_KEY)
    if not isinstance(value, Mapping):
        raise ValueError(f"Harbor row is missing {HARBOR_TASK_CONFIG_KEY!r}")
    return harbor.TrialTaskConfig.model_validate(dict(value))


def _task_local_path(task_config: Any) -> Path | None:
    get_local_path = getattr(task_config, "get_local_path", None)
    if callable(get_local_path):
        return Path(get_local_path()).expanduser().resolve()
    if isinstance(task_config, Mapping) and task_config.get("path"):
        return Path(str(task_config["path"])).expanduser().resolve()
    return None


def task_initial_instruction(task_config: Any) -> str:
    """Read the exact local instruction Harbor will provide to the agent."""
    task_path = _task_local_path(task_config)
    if task_path is None:
        raise ValueError("TITO benchmark task needs a resolved local path")
    instruction_path = task_path / "instruction.md"
    if not instruction_path.is_file():
        raise ValueError(f"Harbor task instruction is missing: {instruction_path}")
    return instruction_path.read_text(encoding="utf-8")


def task_name_from_row(row: Mapping[str, Any]) -> str:
    name = row.get("task_name")
    return str(name) if name else "unknown-task"


def _safe_trial_name(run_id: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", run_id).strip("-.")
    return (normalized or "harbor-tito")[-180:]


def load_harbor_trial_config(
    source: Mapping[str, Any] | str | Path | None,
) -> dict[str, Any]:
    """Load an optional Harbor ``TrialConfig`` template without reducing it."""

    if source is None:
        return {}
    if isinstance(source, Mapping):
        document = dict(source)
    elif isinstance(source, (str, Path)):
        config_path = Path(source).expanduser()
        with config_path.open(encoding="utf-8") as handle:
            document = yaml.safe_load(handle) or {}
    else:
        raise TypeError("Harbor trial config must be a mapping or YAML path")
    if not isinstance(document, Mapping):
        raise ValueError("Harbor trial config must contain a YAML mapping")
    return copy.deepcopy(dict(document))


def _config_section(document: dict[str, Any], name: str) -> dict[str, Any]:
    value = document.get(name)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"Harbor trial config {name!r} must be a mapping")
    return copy.deepcopy(dict(value))


def _task_document(task_config: Any) -> Mapping[str, Any] | None:
    """Read one resolved local task's declarative Harbor configuration."""

    task_path = _task_local_path(task_config)
    if task_path is None:
        return None
    config_path = task_path / "task.toml"
    if not config_path.is_file():
        return None
    return tomllib.loads(config_path.read_text(encoding="utf-8"))


def _task_prebuilt_image(task_config: Any) -> str | None:
    """Return a prepared task's Harbor-native prebuilt image reference."""

    document = _task_document(task_config)
    if document is None:
        return None
    environment = document.get("environment")
    if not isinstance(environment, Mapping):
        return None
    image = environment.get("docker_image")
    if image is None:
        return None
    value = str(image).strip()
    return value or None


def validate_harbor_environment(environment: str) -> None:
    if environment not in {"docker", "e2b"}:
        raise UserConfigError("Isolated Harbor supports Docker and E2B")


def _build_trial_config(
    harbor: Any,
    *,
    template: Mapping[str, Any] | None,
    task_config: Any,
    run_id: str,
    trials_dir: str | Path,
    harbor_environment: str,
    context_limit: int = 131072,
    output_limit: int = 8192,
    agent_import_path: str,
    agent_version: str,
    agent_provider: str = "fireworks-rl",
    tool_timeout_seconds: int = DEFAULT_HARNESS_TOOL_TIMEOUT_SECONDS,
    tool_profile: str = "coding",
    agent_extra_kwargs: Mapping[str, Any] | None = None,
    docker_stage: DockerTitoStage | None = None,
    e2b_stage: E2BTitoStage | None = None,
    backend: HarborTrialBackend | None = None,
    backend_plan: Any = None,
) -> Any:
    """Merge a native TrialConfig template with Fireworks-owned runtime fields."""

    document = load_harbor_trial_config(template)
    if document.get("install_only"):
        raise ValueError("Harbor RL does not support TrialConfig.install_only")
    if document.get("source_trial") is not None:
        raise ValueError("Harbor RL does not support TrialConfig.source_trial")

    environment = _config_section(document, "environment")
    if environment.get("import_path"):
        raise ValueError("custom Harbor environment import_path is not supported")
    environment.update(type=None, delete=True, force_build=False)
    if backend is not None and e2b_stage is not None and harbor_environment == "e2b":
        backend.configure_environment(
            environment, stage=e2b_stage, task_config=task_config, plan=backend_plan
        )
        if not environment.get("import_path"):
            raise UserConfigError("registered E2B backend did not set an environment import_path")
    elif docker_stage is not None and harbor_environment == "docker":
        environment.update(
            import_path=docker_stage.environment_import_path,
            extra_docker_compose=[docker_stage.overlay],
            force_build=docker_stage.build_task_image,
        )
        if docker_stage.separate_verifier:
            environment["kwargs"] = {"verifier_overlay": str(docker_stage.verifier_overlay)}
    elif e2b_stage is not None and harbor_environment == "e2b":
        environment.update(
            import_path=ENVIRONMENT_IMPORT_PATH,
            kwargs={
                "agent_template": e2b_stage.template,
                "verifier_template": e2b_stage.verifier_template,
            },
        )
    else:
        raise UserConfigError("Harbor trial requires its isolated TITO runtime")

    agent = _config_section(document, "agent")
    agent["name"] = None
    if tool_timeout_seconds < 1:
        raise ValueError("TITO Harbor tool timeout must be positive")
    if tool_profile not in {"coding", "textworld"}:
        raise ValueError(f"unsupported Harbor agent tool profile: {tool_profile!r}")
    agent["import_path"] = agent_import_path
    agent["model_name"] = f"{agent_provider}/policy"
    extra_agent_kwargs = dict(agent_extra_kwargs or {})
    reserved = {"context_limit", "output_limit", "tool_timeout_seconds"}
    clobbered = reserved & extra_agent_kwargs.keys()
    if clobbered:
        raise ValueError(f"agent_extra_kwargs may not override TITO fields: {sorted(clobbered)}")
    agent_kwargs = {
        "context_limit": int(context_limit),
        "output_limit": int(output_limit),
        "tool_timeout_seconds": int(tool_timeout_seconds),
        "version": agent_version,
    }
    if tool_profile != "coding":
        agent_kwargs["tool_profile"] = tool_profile
    agent["kwargs"] = {**agent_kwargs, **extra_agent_kwargs}

    document.update(
        task=task_config,
        trial_name=_safe_trial_name(run_id),
        trials_dir=Path(trials_dir),
        agent=agent,
        environment=environment,
    )
    config = harbor.TrialConfig.model_validate(document)
    return backend.configure_trial(config, plan=backend_plan) if backend is not None else config


def _timing_bracket_seconds(timing: Any) -> float | None:
    if timing is None:
        return None
    started_at = getattr(timing, "started_at", None)
    finished_at = getattr(timing, "finished_at", None)
    if started_at is None or finished_at is None:
        return None
    return max(0.0, (finished_at - started_at).total_seconds())


def _trial_phase_timings(result: Any) -> dict[str, float]:
    """Extract Harbor's TrialResult phase brackets as plain seconds."""
    phases: dict[str, float] = {}
    for name, timing in (
        ("environment_setup_seconds", getattr(result, "environment_setup", None)),
        ("agent_setup_seconds", getattr(result, "agent_setup", None)),
        ("agent_execution_seconds", getattr(result, "agent_execution", None)),
        ("verifier_seconds", getattr(result, "verifier", None)),
    ):
        seconds = _timing_bracket_seconds(timing)
        if seconds is not None:
            phases[name] = seconds
    wall = _timing_bracket_seconds(result)
    if wall is not None:
        phases["trial_wall_seconds"] = wall
    return phases


_TRIAL_ARTIFACT_SLACK_SECONDS = 900.0


def _trial_run_timeout_seconds(trial: Any) -> float | None:
    """Whole-trial bound from the budgets Harbor computed for *this* trial.

    Harbor times the agent/verifier/build phases individually, but the gaps
    between them (artifact collection, provider round trips) can hang forever
    on a silently broken provider stream — no exception, no retry. This bound
    converts the infinite hang into a bounded one; the retry machinery runs a
    fresh trial.

    The budgets must come from the trial, not from the task source: a
    ``TaskConfig`` carries ``name``/``git_url``/``path`` and nothing about
    phase timeouts, so reading them there silently produced the same default
    bound for every task. That default (5400s) sits *below* a DeepSWE agent
    budget, so the bound fired on healthy trials and discarded up to 90
    minutes of work per firing. Harbor already resolves each budget in
    ``Trial._compute_*_timeout_sec``.

    Returns ``None`` when Harbor leaves the agent unbounded: no declared
    budget means no derivable bound, and an invented one would truncate work
    the task explicitly allowed.
    """

    def _budget(name: str, default: float | None) -> float | None:
        value = getattr(trial, name, None)
        if value is None:
            return default
        return max(0.0, float(value))

    agent = _budget("_agent_timeout_sec", None)
    if agent is None:
        return None
    verifier = _budget("_verifier_timeout_sec", 600.0) or 0.0
    setup = _budget("_agent_setup_timeout_sec", 900.0) or 0.0
    build = _budget("_environment_build_timeout_sec", 600.0) or 0.0
    # A task with a separate verifier environment builds twice, each under its
    # own build timeout. Budget both so a slow second build cannot make the
    # bound fire on a healthy trial.
    bound = agent + verifier + setup + 2.0 * build + _TRIAL_ARTIFACT_SLACK_SECONDS
    # Never bound below the agent's own budget plus collection slack, however
    # the other phases are configured.
    return max(bound, agent + _TRIAL_ARTIFACT_SLACK_SECONDS)


@dataclass(frozen=True)
class HarborTrialOutcome:
    task_name: str
    trial_name: str
    trial_path: Path
    reward: float | None
    rewards: dict[str, float]
    exception_type: str | None
    exception_message: str | None
    environment_type: str = "docker"
    trajectory_artifact: Any | None = None
    artifact_manifest: Mapping[str, Any] | None = None
    rollout: RolloutRun | None = None
    phase_timings: Mapping[str, float] = field(default_factory=dict)
    """Client-observed Harbor phase brackets in seconds (environment/agent
    setup, agent execution, verifier, trial wall). Empty when Harbor did not
    record them."""
    reward_source: Literal["verifier", "terminal_fallback", "malformed_tool_call"] | None = None


def _normalize_verifier_rewards(raw_rewards: Mapping[str, Any]) -> dict[str, float]:
    rewards: dict[str, float] = {}
    for key, value in raw_rewards.items():
        if type(value) not in (int, float):
            raise ValueError("Harbor verifier rewards must be finite numbers")
        try:
            reward = float(value)
        except OverflowError as exc:
            raise ValueError("Harbor verifier rewards must be finite numbers") from exc
        if not math.isfinite(reward):
            raise ValueError("Harbor verifier rewards must be finite numbers")
        rewards[str(key)] = reward
    return rewards


def _decode_sidecar_artifact_file(
    path: Path, manifest: Mapping[str, Any], *, verified: bool
) -> TITOTrajectoryArtifact:
    with path.open("rb") as stream:
        return decode_artifact(
            iter(lambda: stream.read(CHUNK_BYTES), b""), manifest, verified=verified
        )


def _retain_isolated_sidecar_diagnostics(source: Path, trial_path: Path) -> None:
    """Keep trusted logs available to the usual failure recorder."""

    root = trial_path / "artifacts"
    for name in ("failures", "debug"):
        src = source / name
        if src.is_dir():
            target = root / "tito" / name
            if not target.resolve().is_relative_to(trial_path.resolve()):
                raise ValueError("Unsafe Harbor TITO diagnostic destination")
            shutil.copytree(src, target, dirs_exist_ok=True)
    for name in (Path(SIDECAR_STDOUT_PATH).name, Path(SIDECAR_STDERR_PATH).name):
        src = source / name
        if src.is_file():
            target = root / _LOG_ARTIFACT_DESTINATION / name
            if not target.resolve().is_relative_to(trial_path.resolve()):
                raise ValueError("Unsafe Harbor TITO log destination")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)


def _retain_isolated_trial_evidence(
    stage: DockerTitoStage | E2BTitoStage, trial_path: Path, inference_key: str
) -> None:
    if any(path.is_symlink() for path in stage.artifacts.rglob("*")):
        raise RecoverableRolloutError(
            "Isolated TITO sidecar produced a symlink in its artifacts",
            reason="artifact_integrity",
        )
    sidecar_exposure = _redact_trial_artifacts(
        stage.artifacts, inference_key, reject=inference_key
    )
    _retain_isolated_sidecar_diagnostics(stage.artifacts, trial_path)
    trial_exposure = _redact_trial_artifacts(
        trial_path, inference_key, stage.issued_bearer(), reject=inference_key
    )
    if sidecar_exposure or trial_exposure:
        raise RecoverableRolloutError(
            "Isolated Harbor TITO recorded an upstream credential outside its launch file",
            reason="credential_exposure",
        )


def _local_receipt(artifact_root: Path) -> tuple[Path, dict[str, Any]]:
    artifact_path = artifact_root / Path(SIDECAR_ARTIFACT_PATH).name
    manifest_path = artifact_root / Path(SIDECAR_ARTIFACT_MANIFEST_PATH).name
    complete_path = artifact_root / "COMPLETE"
    missing = [
        str(path)
        for path in (artifact_path, manifest_path, complete_path)
        if not path.is_file()
    ]
    if missing:
        raise RecoverableRolloutError(
            "Harbor did not collect the complete TITO sidecar artifact: "
            + ", ".join(missing),
            reason="artifact_unsealed",
        )
    with complete_path.open("rb") as stream:
        if stream.read(32) != b"complete\n":
            raise RecoverableRolloutError("Invalid TITO completion marker", reason="artifact_unsealed")
    with manifest_path.open("rb") as stream:
        return artifact_path, read_manifest(stream.read(MAX_MANIFEST_BYTES + 1))


def _load_sidecar_artifact(
    artifact_root: Path, *, expected_identity: tuple[str, str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Validate and decode the receipt in the trusted local runtime directory."""
    try:
        artifact_path, manifest = _local_receipt(artifact_root)
        if expected_identity is not None and (
            manifest.get("trajectory_id"), manifest.get("bundle_digest")
        ) != expected_identity:
            raise RecoverableRolloutError(
                "TITO sidecar artifact does not belong to the current trial",
                reason="artifact_identity",
            )
        artifact = _decode_sidecar_artifact_file(artifact_path, manifest, verified=False)
    except RecoverableRolloutError:
        raise
    except Exception as exc:
        raise RecoverableRolloutError(
            f"TITO sidecar artifact decoding failed: {type(exc).__name__}: {exc}",
            reason="artifact_integrity",
        ) from exc
    return artifact, manifest


def _publish_verified_receipt(
    trial_path: Path,
    received: tuple[Path, dict[str, Any]] | None,
    local_artifacts: Path | None,
) -> None:
    if local_artifacts is not None:
        marker = local_artifacts / "trajectory.decoded"
        if not marker.is_file():
            return
        received = _local_receipt(local_artifacts)
    if received is not None and received[0].with_suffix(".decoded").is_file():
        retain_receipt(*received, trial_path)


async def run_harbor_trial(
    *,
    task_config: Any,
    inference_key: str,
    run_id: str,
    harbor_environment: str,
    sidecar_bundle_path: str | Path,
    sidecar_launch_spec: str,
    trial_config: Any | None = None,
    trials_dir: str | Path | None = None,
    context_limit: int = 131072,
    output_limit: int = 8192,
    agent_import_path: str,
    agent_version: str,
    agent_provider: str = "fireworks-rl",
    reward_key: str = "reward",
    terminal_failure_reward: float | None = None,
    tool_timeout_seconds: int = DEFAULT_HARNESS_TOOL_TIMEOUT_SECONDS,
    tool_profile: str = "coding",
    agent_extra_kwargs: Mapping[str, Any] | None = None,
    retry_include_exceptions: Any = DEFAULT_HARBOR_RETRYABLE_EXCEPTIONS,
    artifact_processor: ArtifactProcessPool | None = None,
    materializer: Callable[[HarborTrialOutcome], RolloutRun | None] | None = None,
    require_trajectory_artifact: bool = True,
    retain_compact_artifact: bool | None = None,
    _e2b_template: E2BTemplateRecord | None = None,
    _backend: HarborTrialBackend | None = None,
    _backend_plan: Any = None,
) -> HarborTrialOutcome:
    """Run one TITO-backed agent through Harbor's native Trial lifecycle.

    ``retain_compact_artifact`` publishes a streamed receipt into the trial
    directory, as Harbor collection would. ``None`` retains it only when the
    caller configured ``trials_dir``; pass ``False`` for a caller-owned
    temporary directory.
    """

    if artifact_processor is not None and materializer is None:
        raise ValueError("process artifact handling requires a rollout materializer")
    from training.examples.harbor_rl.tito._ingress import require_harbor_request_policy

    validate_harbor_environment(harbor_environment)
    if _backend is not None and harbor_environment != "e2b":
        raise UserConfigError("a registered backend requires the E2B environment")
    if _backend is not None and _e2b_template is not None:
        raise UserConfigError("a registered backend cannot use an isolated-v2 template")
    if harbor_environment == "e2b" and _e2b_template is None and _backend is None:
        raise UserConfigError("Harbor E2B requires a prepared isolated template")
    if harbor_environment == "docker" and _e2b_template is not None:
        raise UserConfigError("An E2B template requires the E2B environment")

    harbor = _require_harbor()
    try:
        require_harbor_request_policy()
    except RuntimeError as exc:
        raise UserConfigError(str(exc)) from exc
    reward_key = str(reward_key).strip()
    if not reward_key:
        raise ValueError("Harbor reward key must not be empty")
    retry_names = validate_harbor_retry_exceptions(retry_include_exceptions)
    if harbor_environment == "e2b":
        # The sandbox cannot resume a partially executed command. Retry the
        # whole trajectory with a fresh VM and receipt identity.
        retry_names |= E2B_SANDBOX_LOSS_ERRORS
    template = load_harbor_trial_config(trial_config)
    configured_trials_dir = trials_dir or template.get("trials_dir")
    temp_dir = (
        tempfile.TemporaryDirectory(prefix="harbor-tito-")
        if configured_trials_dir is None
        else None
    )
    trial_root = (
        Path(temp_dir.name)
        if temp_dir is not None
        else Path(configured_trials_dir).expanduser().absolute()
    )
    cleanup = temp_dir if temp_dir is not None else nullcontext()
    retain_compact_artifact = temp_dir is None and retain_compact_artifact is not False
    async with AsyncExitStack() as receipt_scope:
        receipt_scope.enter_context(cleanup)
        task_path = _task_local_path(task_config)
        if task_path is None:
            raise UserConfigError("Isolated Harbor requires a resolved local task")
        spec = json.loads(sidecar_launch_spec)
        bundle_path = Path(sidecar_bundle_path)
        docker_stage = None
        e2b_stage = None
        if _backend is not None:
            artifacts = Path(receipt_scope.enter_context(
                tempfile.TemporaryDirectory(prefix="harbor-e2b-tito-")
            ))
            e2b_stage = _backend.create_stage(
                bundle=bundle_path,
                task_config=task_config,
                template=template,
                launch_spec=spec,
                artifacts=artifacts,
                plan=_backend_plan,
            )
            if e2b_stage.artifacts != artifacts:
                raise ValueError("registered E2B stage must use the assigned artifact directory")
            isolated_stage = e2b_stage
        else:
            # The built-in isolated runtime validates Docker and prepared E2B
            # tasks here. Registered backends validate their own task format.
            from training.examples.harbor_rl.sandboxes.docker.compose_policy import (
                has_local_dockerfile,
                read_isolated_task_services,
            )

            environment_dir = task_path / "environment"
            prebuilt_image = _task_prebuilt_image(task_config)
            separate_verifier = validate_docker_tito_task(
                _task_document(task_config),
                template,
                prebuilt_image=prebuilt_image,
                has_dockerfile=has_local_dockerfile(environment_dir),
                has_prepared_verifier=(
                    _e2b_template is not None and _e2b_template.verifier_template is not None
                ),
            )
            task_services = read_isolated_task_services(environment_dir)
        if _backend is None and _e2b_template is None:
            runtime_image = await run_in_thread(prepare_docker_tito_image)
            docker_stage = receipt_scope.enter_context(
                stage_docker_tito(
                    bundle_path,
                    runtime_image,
                    separate_verifier=separate_verifier,
                    task_services=task_services,
                    build_task_image=prebuilt_image is None,
                )
            )
            isolated_stage = docker_stage
        elif _backend is None:
            # lazy: Docker-only installations do not need e2b.
            from training.examples.harbor_rl.sandboxes.e2b.tito import E2BTitoStage

            if separate_verifier != (_e2b_template.verifier_template is not None):
                raise UserConfigError("Isolated E2B verifier template does not match the task")
            e2b_stage = E2BTitoStage(
                bundle=bundle_path,
                template=_e2b_template.template_name,
                images=_e2b_template.images,
                task_services=task_services,
                sampler_hostname=E2BTitoStage.sampler_host(spec["inference_base_url"]),
                verifier_template=_e2b_template.verifier_template,
            )
            e2b_stage.artifacts = Path(receipt_scope.enter_context(
                tempfile.TemporaryDirectory(prefix="harbor-e2b-tito-")
            ))
            isolated_stage = e2b_stage

        reader_factory = (
            e2b_stage.artifact_reader
            if require_trajectory_artifact and e2b_stage is not None
            else None
        )
        stream_compact = reader_factory is not None
        received = None
        collection_error = None
        transfer_timings: dict[str, float] = {}
        trajectory_id = uuid4().hex
        spec["trajectory_id"] = trajectory_id
        bundle_digest = str(spec["bundle_digest"])
        sidecar_launch_spec = json.dumps(spec, separators=(",", ":"))
        config = _build_trial_config(
            harbor,
            template=template,
            task_config=task_config,
            # An outer retry or resumed run can reuse the logical member ID.
            # Its physical attempt always gets a fresh artifact directory.
            run_id=f"{run_id}-{uuid4().hex}",
            trials_dir=trial_root,
            harbor_environment=harbor_environment,
            context_limit=context_limit,
            output_limit=output_limit,
            agent_import_path=agent_import_path,
            agent_provider=agent_provider,
            agent_version=agent_version,
            tool_timeout_seconds=tool_timeout_seconds,
            tool_profile=tool_profile,
            agent_extra_kwargs=agent_extra_kwargs,
            docker_stage=docker_stage,
            e2b_stage=e2b_stage,
            backend=_backend,
            backend_plan=_backend_plan,
        )
        result = None
        trial_path = trial_root / config.trial_name
        cancellation: asyncio.CancelledError | None = None
        try:
            try:
                trial = await harbor.Trial.create(config)
            except Exception as exc:
                _raise_trial_execution_failure(
                    "before creating a trial", exc, retry_names
                )
            bind_sidecar = getattr(trial.agent, "_bind_policy_runtime", None)
            if bind_sidecar is None:
                raise ValueError("Harbor harness does not support isolated TITO")
            isolated_stage.bind_launch_spec(sidecar_launch_spec)
            bind_sidecar(isolated_stage)
            if docker_stage is not None:
                receipt_scope.callback(docker_stage.abandon_if_open)

            async def abandon_isolated_sidecar(_: Any) -> None:
                if e2b_stage is not None:
                    try:
                        async with asyncio.timeout(10):
                            await e2b_stage.abandon_if_open()
                    except Exception as exc:
                        logger.warning("Could not abandon E2B TITO on cancellation (%s)", type(exc).__name__)
                elif docker_stage is not None:
                    docker_stage.abandon_if_open()

            trial.add_hook(harbor.TrialEvent.CANCEL, abandon_isolated_sidecar)
            if reader_factory is not None:
                async def collect_sealed_artifact(_: Any) -> None:
                    nonlocal received, collection_error
                    current = asyncio.current_task()
                    if received is not None or collection_error is not None or (
                        current is not None and current.cancelling()
                    ):
                        return

                    waiting_since = time.monotonic()
                    permits = artifact_transfer_slots()
                    async with permits:
                        transfer_timings["artifact_admission_seconds"] = time.monotonic() - waiting_since
                        try:
                            # Keep the verified file in a private runner directory
                            # outside the Harbor paths mounted into the sandbox.
                            scratch = receipt_scope.enter_context(
                                tempfile.TemporaryDirectory(prefix="harbor-tito-receipt-")
                            )
                            received = await collect_trajectory(
                                trial.agent_environment, reader_factory,
                                trajectory_id=trajectory_id, bundle_digest=bundle_digest,
                                spool=Path(scratch) / "trajectory.tito",
                                measurements=transfer_timings,
                            )
                        except RecoverableRolloutError as exc:
                            # Harbor still needs to collect its scoring result or agent failure.
                            collection_error = exc
                        except OSError as exc:
                            collection_error = RecoverableRolloutError(
                                f"Could not stage the verified TITO artifact ({type(exc).__name__})",
                                reason="artifact_transfer",
                            )

                trial.add_hook(harbor.TrialEvent.AGENT_END, collect_sealed_artifact)
            _validate_tool_timeout_below_trial(
                trial,
                tool_timeout_seconds=tool_timeout_seconds,
            )
            trial_bound_seconds = _trial_run_timeout_seconds(trial)
            if e2b_stage is not None:
                if trial_bound_seconds is None or not math.isfinite(trial_bound_seconds):
                    raise ValueError("Isolated E2B requires a finite Harbor trial bound")
                trial.agent_environment.bind_stage(
                    e2b_stage,
                    timeout_seconds=math.ceil(trial_bound_seconds) + _E2B_FINALIZATION_SLACK_SECONDS,
                )
                if e2b_stage.verifier_template is not None:
                    verifier_bound = trial._verifier_timeout_sec
                    if verifier_bound is None or not math.isfinite(verifier_bound) or verifier_bound <= 0:
                        raise ValueError("Isolated E2B requires a finite verifier timeout")
                    config.environment.kwargs["verifier_timeout_seconds"] = (
                        math.ceil(verifier_bound) + _E2B_FINALIZATION_SLACK_SECONDS
                    )
            run_started_at = asyncio.get_running_loop().time()
            try:
                # An unbounded agent budget leaves no bound to derive, so the
                # trial runs under Harbor's own phase timeouts alone.
                result = await asyncio.wait_for(
                    trial.run(),
                    timeout=trial_bound_seconds,
                )
            except asyncio.TimeoutError as exc:
                elapsed = asyncio.get_running_loop().time() - run_started_at
                if trial_bound_seconds is None or elapsed < trial_bound_seconds:
                    # Not our bound: a socket timeout, or the one Harbor phase
                    # timeout it does not wrap in a named error (verifier
                    # environment start). Classify it like any other trial
                    # exception instead of reporting a bound that never fired.
                    _raise_trial_execution_failure(
                        "before producing a trial result", exc, retry_names
                    )
                trial_events.record_trial_timeout()
                trial_events.record_failed_trial_wall(elapsed)
                raise RecoverableRolloutError(
                    "Harbor trial exceeded its whole-trial bound "
                    f"({trial_bound_seconds:.0f}s from task phase budgets + "
                    "setup/artifact slack); retrying with a fresh trial",
                    reason="whole_trial_bound",
                ) from exc
            except Exception as exc:
                _raise_trial_execution_failure(
                    "before producing a trial result", exc, retry_names
                )
        except asyncio.CancelledError as exc:
            cancellation = exc
            raise
        finally:
            _withdraw_retained_receipt(trial_path)
            try:
                await finish_before_teardown(
                    run_in_thread(
                        _retain_isolated_trial_evidence, isolated_stage, trial_path, inference_key
                    )
                )
            except Exception as exc:
                if cancellation is not None:
                    # A cleanup exception must not convert cancellation into a
                    # retryable rollout. Delete the generated trial as a
                    # credential-safe fallback and preserve cancellation.
                    try:
                        if trial_path.exists():
                            shutil.rmtree(trial_path)
                    except Exception as delete_error:  # noqa: BLE001
                        cancellation.add_note(
                            "Harbor credential scrub and fallback deletion failed: "
                            f"{delete_error}"
                        )
                    else:
                        cancellation.add_note(
                            "Harbor credential scrub failed; generated trial "
                            "artifacts were deleted"
                        )
                    logger.error(
                        "Harbor credential scrub failed during cancellation: %s",
                        exc,
                        exc_info=True,
                    )
                else:
                    if isinstance(exc, RecoverableRolloutError):
                        raise
                    raise RecoverableRolloutError(
                        f"Harbor trial credential scrub failed: {exc}"
                    ) from exc

        if result is None:
            raise RecoverableRolloutError(
                "Harbor returned from trial.run() without a trial result"
            )
        if result.trial_name != config.trial_name:
            raise RecoverableRolloutError(
                "Harbor result identity changed during one trial: "
                f"{result.trial_name!r} != {config.trial_name!r}"
            )

        exception = result.exception_info
        exception_type = exception.exception_type if exception is not None else None
        retryable_e2b_timeout = _is_retryable_e2b_stream_open_timeout(
            exception,
            harbor_environment=harbor_environment,
        )
        retryable_sidecar_readiness = _is_retryable_e2b_sidecar_readiness_timeout(
            exception,
            harbor_environment=harbor_environment,
        )
        docker_network_pool_exhausted = (
            harbor_environment == "docker"
            and exception is not None
            and exception_type == "RuntimeError"
            and getattr(getattr(result, "environment_setup", None), "started_at", None)
            is not None
            and getattr(getattr(result, "agent_execution", None), "started_at", None)
            is None
            and "all predefined address pools have been fully subnetted"
            in (exception.exception_message or "")
        )
        verifier_result = result.verifier_result
        verifier_started_without_result = (
            verifier_result is None
            and getattr(getattr(result, "verifier", None), "started_at", None) is not None
        )
        phase_timings = {**_trial_phase_timings(result), **transfer_timings}
        if e2b_stage is not None:
            phase_timings.update(e2b_stage.phase_timings)
        if trial_bound_seconds and "trial_wall_seconds" in phase_timings:
            # How close this trial ran to its bound: the signal that says
            # whether the bound is near-firing on healthy trials.
            phase_timings["bound_utilization"] = (
                phase_timings["trial_wall_seconds"] / trial_bound_seconds
            )
        outcome = HarborTrialOutcome(
            task_name=result.task_name,
            trial_name=result.trial_name,
            trial_path=trial_path,
            reward=None,
            rewards={},
            exception_type=exception_type,
            exception_message=exception.exception_message if exception else None,
            environment_type=(
                str(config.environment.type.value)
                if config.environment.type is not None
                else harbor_environment
            ),
            phase_timings=phase_timings,
        )
        if retain_compact_artifact and received is not None and inference_key:
            # The publication happens after Harbor's credential scrub. A
            # terminal reason must still match the artifact, so suppress the
            # diagnostic copy if the verified manifest contains the key.
            retain_compact_artifact = not any(
                isinstance(value, str) and inference_key in value for value in received[1].values()
            )
        process = artifact_processor.run if artifact_processor else run_artifact_task
        cancelled = False
        try:
            return await process(
                _finish_harbor_trial,
                outcome,
                raw_rewards=(verifier_result.rewards or {})
                if verifier_result is not None
                else None,
                reward_key=reward_key,
                terminal_failure_reward=terminal_failure_reward,
                retry_names=retry_names,
                retryable_e2b_timeout=retryable_e2b_timeout,
                retryable_sidecar_readiness=retryable_sidecar_readiness,
                verifier_started_without_result=verifier_started_without_result,
                docker_network_pool_exhausted=docker_network_pool_exhausted,
                materializer=materializer,
                require_trajectory_artifact=require_trajectory_artifact,
                received_artifact=received,
                collection_error=collection_error,
                isolated_artifacts=docker_stage.artifacts if docker_stage is not None else None,
                stream_compact=stream_compact,
                expected_identity=(trajectory_id, bundle_digest),
                retain_compact_artifact=retain_compact_artifact,
            )
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception:
            # The trial ran but produced no trajectory. Its phase brackets are
            # only visible here, in the parent: the worker that raised is a
            # separate process whose counters die with it.
            trial_events.record_failed_trial_phases(outcome.phase_timings)
            raise
        finally:
            if retain_compact_artifact and not cancelled and require_trajectory_artifact:
                try:
                    await run_artifact_task(
                        _publish_verified_receipt,
                        trial_path,
                        received,
                        docker_stage.artifacts if docker_stage is not None else None,
                    )
                except asyncio.CancelledError:
                    _withdraw_retained_receipt(trial_path)
                    raise
                except (OSError, ValueError, RecoverableRolloutError) as exc:
                    logger.warning(
                        "Could not retain TITO receipt for %s (%s)",
                        config.trial_name, type(exc).__name__,
                    )


def _withdraw_retained_receipt(trial_path: Path) -> None:
    try:
        withdraw_receipt(trial_path)
    except OSError as exc:
        logger.warning("Could not clear the previous TITO receipt for %s: %s", trial_path.name, exc.errno)


def _trial_retry_error(
    exception_type: str | None,
    *,
    retry_names: frozenset[str],
    retryable_e2b_timeout: bool,
    retryable_sidecar_readiness: bool,
    verifier_started_without_result: bool,
) -> RecoverableRolloutError | None:
    if retryable_e2b_timeout:
        return RecoverableRolloutError(
            "Harbor E2B command stream did not open before its provider request timeout",
            reason="harbor_e2b_command_timeout",
        )
    if retryable_sidecar_readiness:
        return RecoverableRolloutError(
            "Harbor E2B sidecar did not become ready within its bounded startup window",
            reason="harbor_sidecar_readiness",
        )
    if exception_type == "VerifierTimeoutError" or exception_type in retry_names:
        return RecoverableRolloutError(
            f"Harbor trial ended with retryable {exception_type}",
            reason=exception_type,
        )
    if verifier_started_without_result:
        # Harbor keeps the first exception, so an agent timeout can hide a
        # later verifier failure after verification has started.
        return RecoverableRolloutError(
            "Harbor verifier started but produced no result",
            reason="harbor_verifier_missing_result",
            diagnostics={"final_error_kind": exception_type},
        )
    return None


def _finish_harbor_trial(
    outcome: HarborTrialOutcome,
    *,
    raw_rewards: Mapping[str, Any] | None,
    reward_key: str,
    terminal_failure_reward: float | None,
    retry_names: frozenset[str],
    retryable_e2b_timeout: bool,
    retryable_sidecar_readiness: bool,
    verifier_started_without_result: bool = False,
    docker_network_pool_exhausted: bool = False,
    materializer: Callable[[HarborTrialOutcome], RolloutRun | None] | None = None,
    require_trajectory_artifact: bool = True,
    received_artifact: tuple[Path, dict[str, Any]] | None = None,
    collection_error: RecoverableRolloutError | None = None,
    isolated_artifacts: Path | None = None,
    stream_compact: bool = False,
    expected_identity: tuple[str, str] | None = None,
    retain_compact_artifact: bool = False,
) -> HarborTrialOutcome:
    """Validate, select rewards and materialize while the artifact stays local."""
    exception_type = outcome.exception_type
    retry_error = _trial_retry_error(
        exception_type,
        retry_names=retry_names,
        retryable_e2b_timeout=retryable_e2b_timeout,
        retryable_sidecar_readiness=retryable_sidecar_readiness,
        verifier_started_without_result=verifier_started_without_result,
    )
    trajectory_artifact = None
    artifact_manifest = None
    if require_trajectory_artifact:
        try:
            if collection_error is not None:
                raise collection_error
            if stream_compact:
                if received_artifact is None:
                    raise RecoverableRolloutError(
                        "Harbor did not run the sealed trajectory receipt hook",
                        reason="artifact_unsealed",
                    )
                artifact_path, artifact_manifest = received_artifact
                started = time.monotonic()
                try:
                    trajectory_artifact = _decode_sidecar_artifact_file(
                        artifact_path, artifact_manifest, verified=True
                    )
                except Exception as exc:
                    raise RecoverableRolloutError(
                        "TITO sidecar artifact could not be decoded",
                        reason="artifact_integrity",
                    ) from exc
                outcome = replace(outcome, phase_timings={
                    **outcome.phase_timings,
                    "artifact_codec_seconds": time.monotonic() - started,
                })
            elif isolated_artifacts is not None:
                trajectory_artifact, artifact_manifest = _load_sidecar_artifact(
                    isolated_artifacts, expected_identity=expected_identity
                )
                artifact_path = isolated_artifacts / Path(SIDECAR_ARTIFACT_PATH).name
            else:
                raise RecoverableRolloutError(
                    "Harbor has no trusted TITO receipt", reason="artifact_unsealed"
                )
            if retain_compact_artifact:
                try:
                    artifact_path.with_suffix(".decoded").touch()
                except OSError as exc:
                    logger.warning("Could not mark decoded TITO receipt for %s: %s", outcome.trial_name, exc.errno)
        except RecoverableRolloutError as exc:
            retained = []
            try:
                # lazy: new SDK diagnostics are needed only for failed TITO trials.
                from fireworks.training.sdk import dump_tito_failure_trace

                collected_root = outcome.trial_path / "artifacts" / "tito" / "failures"
                # A killed sidecar leaves in-flight trajectory traces pending.
                collected_traces = [
                    *collected_root.glob("*/failed/*.jsonl"),
                    *collected_root.glob("*/pending/*.jsonl"),
                ]
                for source in sorted(collected_traces):
                    path = dump_tito_failure_trace(
                        None, exc, code="tito_cookbook_artifact_error", source_trace=source,
                        source_trace_root=outcome.trial_path,
                    )
                    if path is not None:
                        retained.append(path)
                        logger.error(
                            "Harbor artifact unavailable; retained sidecar evidence code=tito_cookbook_artifact_error trace_path=%s",
                            path,
                        )
            except Exception as diagnostic_error:
                logger.warning("Harbor detached failure trace unavailable: %s", type(diagnostic_error).__name__)
            exc.reason = exc.reason or "harbor_artifact_unavailable"
            exc.trace_paths = tuple(retained)
            if retry_error is not None:
                retry_error.trace_paths = exc.trace_paths
                raise retry_error from exc
            if docker_network_pool_exhausted:
                raise InfrastructureTrajectoryDiscardError(
                    "Docker exhausted its address pools while creating the isolated Harbor network",
                    "harbor_docker_network_pool_exhausted",
                    retained[0] if retained else None,
                    diagnostics={"final_error_kind": exception_type},
                ) from exc
            if exception_type is not None:
                raise InfrastructureTrajectoryDiscardError(
                    "Harbor did not collect a valid TITO artifact after an agent failure",
                    "harbor_artifact_unavailable",
                    retained[0] if retained else None,
                    diagnostics={"final_error_kind": exception_type},
                ) from exc
            raise
    malformed = getattr(trajectory_artifact, "malformed_tool_call", None)
    if malformed is not None and retry_error is not None:
        try:
            # lazy: TITO diagnostics load only when a retry needs evidence.
            from fireworks.training.sdk import dump_tito_failure_trace

            failure = trajectory_artifact.metadata["tito_failure"]
            path = Path(failure.get("trace_path") or "missing").name
            collected = outcome.trial_path / "artifacts" / "tito" / "failures"
            source = next(collected.rglob(path), None)
            code = "harbor_malformed_tool_with_retry"
            saved = []
            if source is not None:
                # Keep the collected JSONL separate from the newly redacted record.
                saved.append(dump_tito_failure_trace(
                    None, retry_error, code=code, source_trace=source, source_trace_root=outcome.trial_path
                ))
            # A retry can delete the workspace. Preserve its original evidence first.
            saved.append(dump_tito_failure_trace(trajectory_artifact, retry_error, code=code))
            retry_error.trace_paths = tuple(path for path in saved if path is not None)
        except Exception as exc:
            logger.warning("Could not retain Harbor retry evidence for %s: %s", outcome.trial_name, type(exc).__name__)
        raise retry_error
    malformed_tool_call = malformed is not None and exception_type in {None, "NonZeroAgentExitCodeError"}
    if malformed_tool_call:
        raw_rewards = {reward_key: 0.0}
    elif trajectory_artifact is not None:
        error = trajectory_discard_error(trajectory_artifact)
        if error is not None:
            # lazy: new SDK diagnostics are needed only for failed TITO trials.
            from fireworks.training.sdk import dump_tito_failure_trace

            collected_root = outcome.trial_path / "artifacts" / "tito" / "failures"
            name = Path(error.trace_path or "missing").name
            source_trace = next(collected_root.rglob(name), None) if collected_root.exists() else None
            trace_path = dump_tito_failure_trace(
                trajectory_artifact,
                error,
                code=error.code,
                source_trace=source_trace,
                source_trace_root=outcome.trial_path,
            )
            raise DiscardTrajectoryError(
                f"Discarding Harbor trajectory: code={error.code} trace_path={trace_path}",
                error.code,
                trace_path,
                diagnostics=error.diagnostics,
            )
    if retry_error is not None:
        # A partial verifier result cannot turn an interrupted trial into a
        # trainable negative example.
        raise retry_error

    context_budget_exhausted = (
        trajectory_artifact is not None
        and trajectory_artifact.status == "failed"
        and trajectory_artifact.terminal_reason == "context_budget_exhausted"
    )
    agent_limit_reached = context_budget_exhausted or exception_type == "AgentTimeoutError"
    reward_source: Literal["verifier", "terminal_fallback", "malformed_tool_call"] = (
        "malformed_tool_call" if malformed_tool_call else "verifier"
    )
    if raw_rewards is None:
        if agent_limit_reached and terminal_failure_reward is not None:
            reward_source = "terminal_fallback"
            raw_rewards = {reward_key: terminal_failure_reward}
        elif exception_type is not None or agent_limit_reached:
            reason = "harbor_agent_limit_without_reward" if agent_limit_reached else "harbor_agent_error_without_reward"
            error = DiscardTrajectoryError(
                "Harbor agent ended without a verifier reward",
                reason,
                diagnostics={"final_error_kind": exception_type},
            )
            if trajectory_artifact is not None:
                # lazy: needed only for failed trials, before workspace teardown.
                from fireworks.training.sdk import dump_tito_failure_trace

                error.trace_path = dump_tito_failure_trace(trajectory_artifact, error, code=reason)
            raise error
    if raw_rewards is None or reward_key not in raw_rewards:
        raise RecoverableRolloutError(
            f"Harbor trial {outcome.trial_name!r} did not produce a usable reward",
            reason="harbor_missing_verifier_reward",
        )

    try:
        rewards = _normalize_verifier_rewards(raw_rewards)
    except ValueError as exc:
        raise RecoverableRolloutError(
            str(exc),
            reason="harbor_invalid_verifier_reward",
        ) from exc
    reward = rewards[reward_key]

    outcome = replace(
        outcome,
        reward=reward,
        rewards=rewards,
        reward_source=reward_source,
        trajectory_artifact=trajectory_artifact,
        artifact_manifest=artifact_manifest,
    )
    if materializer is not None:
        rollout = materializer(outcome)
        # Returning only the materialized contract releases the large artifact in
        # this worker before ProcessPoolExecutor serializes the result.
        return replace(outcome, trajectory_artifact=None, rollout=rollout)
    return outcome
