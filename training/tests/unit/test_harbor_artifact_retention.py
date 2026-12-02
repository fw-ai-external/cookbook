"""Publish streamed TITO receipts into caller-retained Harbor trial directories."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import inspect
import json
import os
import sys
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from fireworks.training.sdk import TITOMetricSummary, TITOTrajectoryArtifact

import training.examples.harbor_rl.sandboxes.artifacts as sandbox_artifacts
import training.examples.harbor_rl.tito._artifact_transfer as transfer
import training.examples.harbor_rl.tito.trial as harbor_adapter
from training.examples.harbor_rl.sandboxes.e2b import artifacts as e2b_artifacts
from training.examples.harbor_rl.tito.sidecar import (
    SIDECAR_ARTIFACT_MANIFEST_PATH,
    SIDECAR_ARTIFACT_PATH,
    SIDECAR_COMPLETE_PATH,
)
from training.utils.rl.async_rl.errors import RecoverableRolloutError

COMPACT = Path("artifacts/tito/compact")
PUBLISHED = {"trajectory.tito", "trajectory.json", "COMPLETE"}


class _ProviderNotFound(Exception):
    pass


class _SandboxGone(Exception):
    pass


@pytest.fixture(autouse=True)
def _stub_provider_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fake provider SDK error modules: no real sandbox or optional SDK is used.
    monkeypatch.setitem(
        sys.modules,
        "daytona.common.errors",
        SimpleNamespace(DaytonaNotFoundError=_ProviderNotFound),
    )
    monkeypatch.setitem(
        sys.modules,
        "e2b.exceptions",
        SimpleNamespace(
            FileNotFoundException=_ProviderNotFound,
            SandboxNotFoundException=_SandboxGone,
            SandboxNotRunningException=_SandboxGone,
        ),
    )
    monkeypatch.setattr(
        sandbox_artifacts, "e2b_supports_artifact_streaming", lambda: True
    )


def _payloads(spec: dict, *, corrupt: str | None = None) -> dict[str, bytes]:
    artifact = TITOTrajectoryArtifact(
        trajectory_id=spec["trajectory_id"],
        serving_affinity_key_hash="affinity",
        metadata={"text": "receipt " * 4096},
        status="completed",
        terminal_reason=None,
        segments=(),
        calls=(),
        response_attempts=(),
        metrics=TITOMetricSummary(counters={}, distributions={}),
        started_at=1,
        finished_at=2,
    )
    packed = artifact.pack()
    files = {
        SIDECAR_COMPLETE_PATH: b"complete\n",
        SIDECAR_ARTIFACT_MANIFEST_PATH: json.dumps(
            {
                "schema_version": 1,
                "bundle_digest": spec["bundle_digest"],
                "trajectory_id": spec["trajectory_id"],
                "status": "completed",
                "terminal_reason": None,
                "bytes": len(packed),
                "sha256": hashlib.sha256(packed).hexdigest(),
            }
        ).encode(),
        SIDECAR_ARTIFACT_PATH: packed,
    }
    if corrupt == "checksum":
        files[SIDECAR_ARTIFACT_PATH] = packed[:-1] + bytes([packed[-1] ^ 1])
    elif corrupt == "unsealed":
        del files[SIDECAR_COMPLETE_PATH]
    return files


class _Sandbox:
    """One live sandbox filesystem. Teardown makes every later read fail."""

    def __init__(self, files: dict[str, bytes]):
        self.files = files
        self.calls: list[str] = []
        self.torn_down = False

    def read(self, path: str) -> bytes:
        self.calls.append(path)
        if self.torn_down:
            raise _SandboxGone(path)
        try:
            return self.files[path]
        except KeyError as exc:
            raise _ProviderNotFound(path) from exc


def _chunks(payload: bytes):
    async def stream():
        for offset in range(0, len(payload), 4093):
            yield payload[offset : offset + 4093]

    return stream()


class _DaytonaFs:
    def __init__(self, sandbox: _Sandbox):
        self.sandbox = sandbox

    async def download_file_stream(self, path, *, timeout):
        assert timeout > 0
        return _chunks(self.sandbox.read(path))


class _E2BFiles:
    def __init__(self, sandbox: _Sandbox):
        self.sandbox = sandbox

    async def read(self, path, *, format, request_timeout):
        assert format == "stream" and request_timeout > 0
        return _chunks(self.sandbox.read(path))


def _docker_environment(sandbox: _Sandbox, root: Path, monkeypatch) -> object:
    """Run the real Docker reader against a fake ``docker exec`` executable."""
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    docker = bin_dir / "docker"
    # argv: exec <container> sh -c <script> <name> <path>
    docker.write_text(
        '#!/bin/sh\n'
        'printf "%s\\n" "$7" >> "$FAKE_DOCKER_ROOT/calls"\n'
        'test -e "$FAKE_DOCKER_ROOT/torn-down" && exit 1\n'
        'exec sh -c "$5" "$6" "$FAKE_DOCKER_ROOT/fs$7"\n'
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_DOCKER_ROOT", str(root))

    class Environment:
        async def _run_docker_compose_command(self, args):
            assert args == ["ps", "-q", "main"]
            return SimpleNamespace(stdout="0123456789ab\n")

    def materialize() -> None:
        for path, payload in sandbox.files.items():
            target = root / "fs" / path.lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)

    sandbox.materialize = materialize
    return Environment()


def _environment(transport: str, sandbox: _Sandbox, tmp_path: Path, monkeypatch):
    if transport == "daytona":
        return SimpleNamespace(_sandbox=SimpleNamespace(fs=_DaytonaFs(sandbox)))
    if transport == "e2b":
        return SimpleNamespace(_sandbox=SimpleNamespace(files=_E2BFiles(sandbox)))
    return _docker_environment(sandbox, tmp_path / "docker", monkeypatch)


def _docker_calls(tmp_path: Path) -> list[str]:
    calls = tmp_path / "docker" / "calls"
    return calls.read_text().split() if calls.exists() else []


class _EnvironmentType(str, Enum):
    E2B = "e2b"
    DOCKER = "docker"
    DAYTONA = "daytona"


class _Config(SimpleNamespace):
    @classmethod
    def model_validate(cls, value):
        value = dict(value)
        for key in ("agent", "environment", "verifier"):
            if isinstance(value.get(key), dict):
                value[key] = cls(**value[key])
        return cls(**value)


def _harbor(
    transport: str,
    tmp_path: Path,
    monkeypatch,
    *,
    corrupt: str | None = None,
    exception_type: str | None = None,
    before_return=None,
    sandboxes: list | None = None,
):
    class Trial:
        _agent_timeout_sec = 7200

        def __init__(self, config):
            self.config = config
            spec = json.loads(config.agent.kwargs["sidecar_launch_spec"])
            self.sandbox = _Sandbox(_payloads(spec, corrupt=corrupt))
            self.agent_environment = _environment(
                transport, self.sandbox, tmp_path, monkeypatch
            )
            if sandboxes is not None:
                sandboxes.append((spec, self.sandbox))
            self.hooks = []

        @classmethod
        async def create(cls, config):
            return cls(config)

        def add_hook(self, event, hook):
            assert event == "agent-end"
            self.hooks.append(hook)

        async def run(self):
            trial_path = Path(self.config.trials_dir) / self.config.trial_name
            trial_path.mkdir(parents=True)
            if hasattr(self.sandbox, "materialize"):
                self.sandbox.materialize()
            for hook in self.hooks:
                await hook(None)
            # Harbor stops and deletes the sandbox before trial.run returns.
            self.sandbox.torn_down = True
            (tmp_path / "docker").mkdir(exist_ok=True)
            (tmp_path / "docker" / "torn-down").touch()
            if before_return is not None:
                before_return(trial_path)
            verified = exception_type is None
            return SimpleNamespace(
                task_name="example",
                trial_name=self.config.trial_name,
                verifier_result=(
                    SimpleNamespace(rewards={"reward": 1.0}) if verified else None
                ),
                exception_info=(
                    None
                    if verified
                    else SimpleNamespace(
                        exception_type=exception_type,
                        exception_message="verifier did not finish",
                    )
                ),
            )

    return SimpleNamespace(
        EnvironmentType=_EnvironmentType,
        TrialConfig=_Config,
        TrialEvent=SimpleNamespace(AGENT_END="agent-end"),
        Trial=Trial,
    )


def _task(tmp_path: Path) -> dict[str, str]:
    task = tmp_path / "task"
    task.mkdir(exist_ok=True)
    (task / "task.toml").write_text("")
    return {"path": str(task)}


def _run(transport: str, tmp_path: Path, **overrides):
    kwargs = dict(
        task_config=_task(tmp_path),
        inference_key="inference-key",
        run_id="member-0",
        harbor_environment=transport,
        sidecar_bundle_path=tmp_path / "bundle.zip",
        sidecar_launch_spec=json.dumps(
            {"bundle_digest": "bundle-a", "inference_base_url": "https://api.fireworks.ai"}
        ),
        trials_dir=tmp_path / "trials",
        agent_import_path="agent:Agent",
        agent_version="1",
        materializer=lambda outcome: outcome.trajectory_artifact.trajectory_id,
    )
    return asyncio.run(harbor_adapter.run_harbor_trial(**(kwargs | overrides)))


def _count_decodes(monkeypatch) -> list[int]:
    decodes = []
    original = harbor_adapter.decode_artifact

    def counted(*args, **kwargs):
        decodes.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(harbor_adapter, "decode_artifact", counted)
    return decodes


def _only_trial(tmp_path: Path) -> Path:
    (trial_path,) = (tmp_path / "trials").iterdir()
    return trial_path


@pytest.mark.parametrize("transport", ["docker", "daytona", "e2b"])
@pytest.mark.parametrize("retain", [None, False])
def test_retained_trial_publishes_only_the_verified_receipt(
    monkeypatch, tmp_path, transport, retain
):
    sandboxes = []
    monkeypatch.setattr(
        harbor_adapter,
        "_require_harbor",
        lambda: _harbor(transport, tmp_path, monkeypatch, sandboxes=sandboxes),
    )
    decodes = _count_decodes(monkeypatch)

    outcome = _run(transport, tmp_path, retain_compact_artifact=retain)

    ((spec, sandbox),) = sandboxes
    calls = _docker_calls(tmp_path) if transport == "docker" else sandbox.calls
    assert outcome.reward == 1.0
    assert outcome.rollout == spec["trajectory_id"]
    # One remote read per file, all before teardown, and one decode for training.
    assert calls == [
        SIDECAR_COMPLETE_PATH,
        SIDECAR_ARTIFACT_MANIFEST_PATH,
        SIDECAR_ARTIFACT_PATH,
    ]
    assert len(decodes) == 1
    compact = _only_trial(tmp_path) / COMPACT
    if retain is False:
        assert not compact.exists()
        return
    assert {path.name for path in compact.iterdir()} == PUBLISHED
    assert all(path.stat().st_mode & 0o077 == 0 for path in compact.iterdir())
    assert (compact / "trajectory.tito").read_bytes() == sandbox.files[
        SIDECAR_ARTIFACT_PATH
    ]
    # Harbor's own collection loader accepts the published set unchanged.
    artifact, manifest = harbor_adapter._load_sidecar_artifact(_only_trial(tmp_path))
    assert artifact.trajectory_id == manifest["trajectory_id"] == spec["trajectory_id"]
    assert manifest["bundle_digest"] == "bundle-a"


def test_materialization_failure_retains_the_verified_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        harbor_adapter, "_require_harbor", lambda: _harbor("e2b", tmp_path, monkeypatch)
    )

    def fail_materialization(outcome: harbor_adapter.HarborTrialOutcome) -> None:
        assert outcome.trajectory_artifact is not None
        raise RuntimeError("materialization failed")

    with pytest.raises(RuntimeError, match="materialization failed"):
        _run("e2b", tmp_path, materializer=fail_materialization)

    trial_path = _only_trial(tmp_path)
    assert {path.name for path in (trial_path / COMPACT).iterdir()} == PUBLISHED
    artifact, manifest = harbor_adapter._load_sidecar_artifact(trial_path)
    assert artifact.trajectory_id == manifest["trajectory_id"]


def test_cancelled_artifact_worker_does_not_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(
        harbor_adapter, "_require_harbor", lambda: _harbor("e2b", tmp_path, monkeypatch)
    )

    class CancelAfterDecode:
        async def run(self, function, *args, **kwargs):
            function(*args, **kwargs)
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        _run("e2b", tmp_path, artifact_processor=CancelAfterDecode())
    assert not (_only_trial(tmp_path) / COMPACT / "COMPLETE").exists()


def test_decoded_marker_read_failure_keeps_training_outcome(tmp_path, monkeypatch):
    monkeypatch.setattr(
        harbor_adapter, "_require_harbor", lambda: _harbor("e2b", tmp_path, monkeypatch)
    )
    original = Path.is_file

    def marker_error(path):
        if path.suffix == ".decoded":
            raise OSError(errno.EIO, "diagnostic read failed")
        return original(path)

    monkeypatch.setattr(Path, "is_file", marker_error)
    outcome = _run("e2b", tmp_path)
    assert outcome.reward == 1.0
    assert not (_only_trial(tmp_path) / COMPACT / "COMPLETE").exists()


def test_temporary_trial_root_is_not_retained(monkeypatch, tmp_path):
    roots = []
    original = harbor_adapter.retain_receipt

    def record(receipt, manifest, trial_path):
        roots.append(trial_path)
        return original(receipt, manifest, trial_path)

    monkeypatch.setattr(
        harbor_adapter, "_require_harbor", lambda: _harbor("daytona", tmp_path, monkeypatch)
    )
    monkeypatch.setattr(harbor_adapter, "retain_receipt", record)
    outcome = _run("daytona", tmp_path, trials_dir=None)
    assert outcome.reward == 1.0
    assert roots == []


@pytest.mark.parametrize("corrupt", ["checksum", "unsealed"])
@pytest.mark.parametrize("transport", ["daytona", "e2b"])
def test_failed_receipt_publishes_nothing(monkeypatch, tmp_path, transport, corrupt):
    def forged(trial_path):
        # A template artifact that lands in the reserved compact path must not
        # survive as a complete set for an attempt whose receipt failed.
        (trial_path / COMPACT).mkdir(parents=True)
        (trial_path / COMPACT / "COMPLETE").write_bytes(b"complete\n")

    monkeypatch.setattr(
        harbor_adapter,
        "_require_harbor",
        lambda: _harbor(
            transport, tmp_path, monkeypatch, corrupt=corrupt, before_return=forged
        ),
    )
    retained = []
    monkeypatch.setattr(
        harbor_adapter, "retain_receipt", lambda *args: retained.append(args)
    )
    with pytest.raises(RecoverableRolloutError) as error:
        _run(transport, tmp_path)
    assert error.value.reason == (
        "artifact_integrity" if corrupt == "checksum" else "artifact_unsealed"
    )
    assert retained == []
    assert list((_only_trial(tmp_path) / COMPACT).iterdir()) == []


@pytest.mark.parametrize(
    "failure", ["disk_full", "symlinked_destination", "stale_forged_set"]
)
def test_retention_problem_never_changes_the_training_outcome(
    monkeypatch, tmp_path, failure
):
    outside = tmp_path / "outside"
    outside.mkdir()

    def prepare(trial_path):
        compact = trial_path / COMPACT
        if failure == "symlinked_destination":
            compact.parent.mkdir(parents=True)
            compact.symlink_to(outside, target_is_directory=True)
            return
        compact.mkdir(parents=True)
        (compact / "trajectory.json").write_text(
            json.dumps({"trajectory_id": "forged", "bundle_digest": "bundle-a"})
        )
        (compact / "trajectory.tito").write_bytes(b"forged")
        (compact / "COMPLETE").write_bytes(b"complete\n")

    def no_space(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "no space left on device")

    monkeypatch.setattr(
        harbor_adapter,
        "_require_harbor",
        lambda: _harbor("e2b", tmp_path, monkeypatch, before_return=prepare),
    )
    if failure == "disk_full":
        monkeypatch.setattr(transfer.shutil, "copyfile", no_space)

    outcome = _run("e2b", tmp_path)

    assert outcome.reward == 1.0
    assert outcome.reward_source == "verifier"
    compact = _only_trial(tmp_path) / COMPACT
    assert list(outside.iterdir()) == []
    if failure == "symlinked_destination":
        assert compact.is_symlink()
    elif failure == "disk_full":
        # No marker, partial file or forged earlier set is left behind.
        assert list(compact.iterdir()) == []
    else:
        manifest = json.loads((compact / "trajectory.json").read_text())
        assert manifest["trajectory_id"] == outcome.rollout
        assert {path.name for path in compact.iterdir()} == PUBLISHED


def test_retry_after_e2b_receipt_before_verifier_success(monkeypatch, tmp_path):
    sandboxes = []
    attempts = iter(["VerifierTimeoutError", None])

    def harbor():
        return _harbor(
            "e2b",
            tmp_path,
            monkeypatch,
            exception_type=next(attempts),
            sandboxes=sandboxes,
        )

    monkeypatch.setattr(harbor_adapter, "_require_harbor", harbor)
    materialized = []

    def materialize(outcome):
        materialized.append(outcome.trajectory_artifact.trajectory_id)
        return outcome.trajectory_artifact.trajectory_id

    with pytest.raises(RecoverableRolloutError) as error:
        _run("e2b", tmp_path, materializer=materialize)
    assert error.value.reason == "VerifierTimeoutError"
    outcome = _run("e2b", tmp_path, materializer=materialize)

    (first_spec, first), (second_spec, second) = sandboxes
    assert first_spec["trajectory_id"] != second_spec["trajectory_id"]
    # The verified first receipt never trains or leaks into the fresh attempt.
    assert materialized == [second_spec["trajectory_id"]]
    assert outcome.rollout == second_spec["trajectory_id"]
    assert first.calls.count(SIDECAR_ARTIFACT_PATH) == 1
    assert second.calls.count(SIDECAR_ARTIFACT_PATH) == 1
    by_trajectory = {}
    for trial_path in (tmp_path / "trials").iterdir():
        artifact, manifest = harbor_adapter._load_sidecar_artifact(trial_path)
        assert artifact.trajectory_id == manifest["trajectory_id"]
        by_trajectory[manifest["trajectory_id"]] = trial_path.name
    assert set(by_trajectory) == {
        first_spec["trajectory_id"],
        second_spec["trajectory_id"],
    }
    assert outcome.trial_name == by_trajectory[second_spec["trajectory_id"]]


def _install_e2b_sdk(monkeypatch, *, read, exceptions):
    package = ModuleType("e2b")
    filesystem = ModuleType("e2b.sandbox_async.filesystem.filesystem")
    filesystem.Filesystem = type("Filesystem", (), {"read": read})
    package.exceptions = exceptions
    monkeypatch.setitem(sys.modules, "e2b", package)
    monkeypatch.setitem(sys.modules, "e2b.exceptions", exceptions)
    for name in ("e2b.sandbox_async", "e2b.sandbox_async.filesystem"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, filesystem.__name__, filesystem)


async def _streaming_read(self, path, format="text", request_timeout=None, stream_idle_timeout=None):
    raise NotImplementedError


async def _buffered_read(self, path, format="text", request_timeout=None):
    raise NotImplementedError


@pytest.mark.parametrize(
    ("sdk", "expected"),
    [
        ("streaming", True),
        ("buffered_stream", False),
        ("missing_not_running_error", False),
        ("absent", False),
    ],
)
def test_e2b_streaming_probe_requires_unbuffered_reads_and_errors(
    monkeypatch, sdk, expected
):
    probe = e2b_artifacts.e2b_supports_artifact_streaming
    exceptions = SimpleNamespace(SandboxNotRunningException=_SandboxGone)
    if sdk == "absent":
        monkeypatch.setitem(sys.modules, "e2b", None)
        monkeypatch.setitem(sys.modules, "e2b.exceptions", None)
    else:
        _install_e2b_sdk(
            monkeypatch,
            read=_buffered_read if sdk == "buffered_stream" else _streaming_read,
            exceptions=(
                SimpleNamespace() if sdk == "missing_not_running_error" else exceptions
            ),
        )
    assert "stream_idle_timeout" in inspect.signature(_streaming_read).parameters
    probe.cache_clear()
    try:
        assert probe() is expected
        # The selector falls back to Harbor collection on unsupported SDKs.
        monkeypatch.setattr(sandbox_artifacts, "e2b_supports_artifact_streaming", probe)
        selected = sandbox_artifacts.artifact_reader_factory(
            "e2b", uses_compose=lambda: False
        )
        assert (selected is not None) is expected
    finally:
        probe.cache_clear()


def test_reader_selection_keeps_harbor_collection_for_unsupported_shapes():
    select = sandbox_artifacts.artifact_reader_factory
    assert select("docker", uses_compose=lambda: True) is not None
    assert select("daytona", uses_compose=lambda: False) is not None
    assert select("daytona", uses_compose=lambda: True) is None
    assert select("modal", uses_compose=lambda: False) is None
