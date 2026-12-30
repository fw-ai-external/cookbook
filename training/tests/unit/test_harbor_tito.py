from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
import stat
import subprocess
import sys
import time
import zipfile
from dataclasses import replace
from enum import Enum
from pathlib import Path
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest

from fireworks.training.sdk import (
    TITOMetricSummary,
    TITOTrajectoryArtifact,
)
from training.examples.harbor_rl.preparation import prepare_harbor_tasks
from training.examples.harbor_rl.tasks.deep_swe.dataset import inspect_deep_swe
from training.examples.harbor_rl.harnesses.mimoagent import (
    prepare_tasks as prepare_mimoagent_tasks,
)
from training.examples.harbor_rl.harnesses.mimoagent import rollout as mimoagent_rollout
from training.examples.harbor_rl.harnesses.mini_swe import prepare_tasks as prepare_mini_swe_tasks
from training.examples.harbor_rl.harnesses.mini_swe import rollout as mini_swe_rollout
from training.examples.harbor_rl.harnesses.opencode import prepare_tasks as prepare_opencode_tasks
from training.examples.harbor_rl.harnesses.opencode import rollout
from training.examples.harbor_rl import common as recipe_common
from training.examples.harbor_rl import train_opencode as opencode_train
from training.examples.harbor_rl.harnesses.opencode.config import _TOOL_TIMEOUT_PLUGIN
from training.examples.harbor_rl.harnesses.opencode.constants import (
    DEFAULT_OPENCODE_VERSION,
    OPENCODE_HARBOR_IMPORT_PATH,
)
from training.examples.harbor_rl.harnesses.pi import prepare_tasks as prepare_pi_tasks
from training.examples.harbor_rl.harnesses.pi import rollout as pi_rollout
from training.examples.harbor_rl.harnesses.exec import quiesce_harness_process
from training.examples.harbor_rl.tito import sidecar as sidecar_runtime
from training.examples.harbor_rl.sandboxes.e2b import config as e2b_config
from training.examples.harbor_rl.sandboxes.e2b import failures as e2b_failures
from training.examples.harbor_rl.tito import rollout as tito_rollout
from training.examples.harbor_rl.tito import trial as harbor_adapter
from training.utils.rl.async_rl.errors import RecoverableRolloutError, DiscardTrajectoryError
from training.utils.rl.rollout import RolloutRun, RolloutSample


def _setup(tmp_path: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        tokenizer=object(),
        tokenizer_id="tokenizer",
        sample_kwargs={
            "max_tokens": 128,
            "temperature": 1.0,
            "logprobs": True,
            "include_routing_matrix": True,
            "echo": False,
            "max_seq_len": 4096,
        },
        sampler=object(),
        inference_base_url="http://deployment",
        api_key="deployment-key",
        model="deployment",
        completions_per_prompt=4,
    )


def _tito(**overrides: Any) -> sidecar_runtime.TITOSidecarSettings:
    return sidecar_runtime.TITOSidecarSettings(
        **{"renderer_name": "renderer", "bundle_root": Path("bundles"), **overrides}
    )


def _harbor(tmp_path: Path | None = None, **overrides: Any) -> tito_rollout.HarborSettings:
    return tito_rollout.HarborSettings(
        **{
            "tito": _tito(),
            "trials_dir": tmp_path or Path.cwd() / ".tito-tests",
            **overrides,
        }
    )


def _artifact(trajectory_id: str = "trajectory-1") -> TITOTrajectoryArtifact:
    now = time.time()
    return TITOTrajectoryArtifact(
        lineage_mode="tree",
        trajectory_id=trajectory_id,
        serving_affinity_key_hash="hash",
        metadata={},
        status="completed",
        terminal_reason=None,
        segments=(),
        calls=(),
        response_attempts=(),
        metrics=TITOMetricSummary(counters={}, distributions={}),
        started_at=now,
        finished_at=now + 1,
    )


def _terminal_artifact(
    *,
    trajectory_id: str = "trajectory-1",
    status: str,
    reason: str | None,
) -> TITOTrajectoryArtifact:
    artifact = _artifact(trajectory_id)
    return TITOTrajectoryArtifact(
        lineage_mode="tree",
        trajectory_id=artifact.trajectory_id,
        serving_affinity_key_hash=artifact.serving_affinity_key_hash,
        metadata=artifact.metadata,
        status=status,
        terminal_reason=reason,
        segments=artifact.segments,
        calls=artifact.calls,
        response_attempts=artifact.response_attempts,
        metrics=artifact.metrics,
        started_at=artifact.started_at,
        finished_at=artifact.finished_at,
    )


def _outcome(
    reward: float = 1.0,
    *,
    environment_type: str = "docker",
    artifact: TITOTrajectoryArtifact | None = None,
) -> harbor_adapter.HarborTrialOutcome:
    return harbor_adapter.HarborTrialOutcome(
        task_name="example",
        trial_name="trial-example",
        trial_path=Path("/tmp/trial-example"),
        reward=reward,
        rewards={"reward": reward},
        exception_type=None,
        exception_message=None,
        environment_type=environment_type,
        trajectory_artifact=artifact or _artifact(),
    )


def _sample_rollout(
    result: TITOTrajectoryArtifact,
    *,
    reward: float,
    max_context_tokens: int | None = None,
    **_: Any,
) -> RolloutRun:
    assert max_context_tokens == 4096
    return RolloutRun(
        segments=[
            RolloutSample(
                tokens=[1, 2],
                logprobs=[0.0, -0.1],
                loss_mask=[0, 1],
                reward=reward,
            )
        ],
        run_id=result.trajectory_id,
        metadata={"tito_metrics": {}},
    )


def _fake_bundle(tmp_path: Path) -> sidecar_runtime.TITOSidecarBundle:
    tmp_path.mkdir(parents=True, exist_ok=True)
    archive = tmp_path / "bundle.zip"
    archive.write_bytes(b"bundle")
    return sidecar_runtime.TITOSidecarBundle(archive, "a" * 64)


def _patch_runner(monkeypatch, tmp_path: Path, run_trial=None) -> None:
    """Stub the sidecar bundle, Harbor task rows and (optionally) the trial."""
    monkeypatch.setattr(
        tito_rollout,
        "build_sidecar_bundle",
        lambda *_, **_kwargs: _fake_bundle(tmp_path / "bundle"),
    )
    monkeypatch.setattr(tito_rollout, "task_config_from_row", lambda _row: {})
    monkeypatch.setattr(
        tito_rollout, "task_initial_instruction", lambda _config: "solve the task"
    )
    if run_trial is not None:
        monkeypatch.setattr(tito_rollout, "run_harbor_trial", run_trial)


def _materialized(kwargs: dict[str, Any], outcome) -> Any:
    """Mimic run_harbor_trial: run the supplied materializer on the outcome."""
    return replace(
        outcome, trajectory_artifact=None, rollout=kwargs["materializer"](outcome)
    )


def test_sidecar_bundle_source_scan_rejects_symlinks(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    target = source / "runtime.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")
    link = source / "linked.py"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    with pytest.raises(ValueError, match="does not support symlinks"):
        list(sidecar_runtime._iter_source_files(source))


class _BundleTokenizerBackend:
    @staticmethod
    def to_str() -> str:
        return '{"model":{"type":"WordLevel","vocab":{"x":0}}}'


class _BundleTokenizer:
    """A local tokenizer stand-in, so bundle tests need no downloads."""

    backend_tokenizer = _BundleTokenizerBackend()
    chat_template = "{{ messages }}"
    special_tokens_map = {"eos_token": "</s>"}

    @staticmethod
    def save_pretrained(path: Path) -> None:
        path.mkdir(parents=True)
        (path / "tokenizer.json").write_text(_BundleTokenizerBackend.to_str())
        (path / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "eos_token": "</s>",
                    "chat_template": _BundleTokenizer.chat_template,
                }
            )
        )
        (path / "chat_template.jinja").write_text(_BundleTokenizer.chat_template)


def _bundle_setup(tmp_path: Path) -> SimpleNamespace:
    setup = _setup(tmp_path)
    setup.tokenizer = _BundleTokenizer()
    return setup


def _extract_bundle(bundle: sidecar_runtime.TITOSidecarBundle, destination: Path) -> Path:
    with zipfile.ZipFile(bundle.path) as archive:
        archive.extractall(destination)
    return destination


def _bundle_env(extracted: Path) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "PYTHONPATH": f"{extracted / 'python-sdk'}:{extracted / 'cookbook'}",
    }


def test_extracted_bundle_imports_serve_dependencies(tmp_path: Path) -> None:
    """Catch missing SDK modules before a live sidecar exits at startup."""
    bundle = sidecar_runtime.build_sidecar_bundle(
        _bundle_setup(tmp_path), tmp_path / "bundles"
    )
    extracted = _extract_bundle(bundle, tmp_path / "extracted")
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from fireworks.training.sdk import "
                "DeploymentSampler, TITOLocalDebugConfig, "
                "TITOLocalDebugSink, TITOFailureTraceConfig"
            ),
        ],
        check=True,
        cwd=extracted,
        env=_bundle_env(extracted),
    )


def test_sidecar_bundle_is_deterministic_and_minimal(tmp_path) -> None:
    setup = _bundle_setup(tmp_path)
    first = sidecar_runtime.build_sidecar_bundle(setup, tmp_path / "bundles")
    second = sidecar_runtime.build_sidecar_bundle(setup, tmp_path / "bundles")
    assert first == second
    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(first.path) as archive:
        names = set(archive.namelist())
        bundled_sdk_init = archive.read("python-sdk/fireworks/training/sdk/__init__.py")
        archive.extractall(extracted)
    assert "cookbook/training/renderer/tito/__init__.py" in names
    assert "cookbook/training/renderer/tito/glm52.py" in names
    assert "cookbook/training/renderer/tito/glm54.py" in names
    assert "cookbook/training/renderer/tito/registry.py" in names
    assert {name for name in names if name.startswith("cookbook/training/tokenization/")} == {
        "cookbook/training/tokenization/__init__.py",
        "cookbook/training/tokenization/contracts.py",
        "cookbook/training/tokenization/fingerprint.py",
        "cookbook/training/tokenization/segmented.py",
    }
    assert "cookbook/training/examples/harbor_rl/tito/sidecar.py" in names
    assert "cookbook/training/examples/harbor_rl/tito/_runtime_config.py" in names
    assert "cookbook/training/examples/harbor_rl/harnesses/exec.py" not in names
    assert "tokenizer/chat_template.jinja" in names
    assert not any("model_formats/" in name for name in names)
    assert "python-sdk/fireworks/training/sdk/tito/_sidecar.py" in names
    sdk_source, _ = sidecar_runtime._source_roots()
    if (sdk_source / "_constants.py").is_file():
        assert "python-sdk/fireworks/training/sdk/_constants.py" in names
    assert any(name.endswith("/tito/_native.abi3.so") for name in names)
    assert "python-sdk/fireworks/training/sdk/tito/_native_musl.abi3.so" not in names
    assert "python-sdk/fireworks/training/sdk/tito/libgcc_s.so.1" not in names
    with zipfile.ZipFile(first.path) as archive:
        assert all(
            info.compress_type == zipfile.ZIP_LZMA for info in archive.infolist()
        )
    assert "python-sdk/fireworks/__init__.py" in names
    assert "python-sdk/fireworks/training/__init__.py" in names
    assert "python-sdk/fireworks/_client.py" not in names
    assert not any(
        "training/renderer/" in name
        and "training/renderer/tito/" not in name
        and name != "cookbook/training/renderer/__init__.py"
        for name in names
    )
    assert not any("/tests/" in name for name in names)
    imported_sdk = importlib.import_module("fireworks.training.sdk")
    assert bundled_sdk_init == Path(imported_sdk.__file__).read_bytes()
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from fireworks.training.sdk import "
                "DeploymentSampler, TITOLocalDebugConfig, "
                "TITOLocalDebugSink, TITOFailureTraceConfig, "
                "TITOSidecar, TrajectoryDriftPolicy; "
                "from training.renderer.tito import "
                "build_sidecar_tito_renderer; "
                "import training.examples.harbor_rl.tito.sidecar"
            ),
        ],
        check=True,
        cwd=extracted,
        env=_bundle_env(extracted),
    )


def test_sidecar_bundle_selects_opt_in_musl_native(tmp_path: Path, monkeypatch) -> None:
    musl = tmp_path / "musl-native.so"
    libgcc = tmp_path / "musl-libgcc.so"
    musl.write_bytes(b"\x7fELFmusl-native-fixture")
    libgcc.write_bytes(b"\x7fELFmusl-libgcc-fixture")
    setup = _bundle_setup(tmp_path)
    ordinary = sidecar_runtime.build_sidecar_bundle(setup, tmp_path / "bundles")
    selected = sidecar_runtime.build_sidecar_bundle(
        setup,
        tmp_path / "bundles",
        musl_native_extension=musl,
        musl_libgcc=libgcc,
    )
    assert selected.digest != ordinary.digest
    assert selected == sidecar_runtime.build_sidecar_bundle(
        setup,
        tmp_path / "bundles",
        musl_native_extension=musl,
        musl_libgcc=libgcc,
    )
    extracted = _extract_bundle(selected, tmp_path / "extracted")
    native_dir = extracted / "python-sdk/fireworks/training/sdk/tito"
    manifest = json.loads((extracted / "manifest.json").read_text())
    assert (native_dir / "_native_musl.abi3.so").read_bytes() == musl.read_bytes()
    assert (native_dir / "libgcc_s.so.1").read_bytes() == libgcc.read_bytes()
    assert manifest["musl_native_sha256"] == hashlib.sha256(musl.read_bytes()).hexdigest()
    assert manifest["musl_libgcc_sha256"] == hashlib.sha256(libgcc.read_bytes()).hexdigest()

    original = (native_dir / "_native.abi3.so").read_bytes()
    monkeypatch.setattr(sidecar_runtime, "SIDECAR_BUNDLE_ROOT", str(extracted))
    monkeypatch.setattr(sidecar_runtime, "_python_uses_musl", lambda: False)
    sidecar_runtime._select_native_extension(manifest)
    assert (native_dir / "_native.abi3.so").read_bytes() == original
    monkeypatch.setattr(sidecar_runtime, "_python_uses_musl", lambda: True)
    sidecar_runtime._select_native_extension(manifest)
    assert (native_dir / "_native.abi3.so").read_bytes() == musl.read_bytes()

    (native_dir / "libgcc_s.so.1").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        sidecar_runtime._select_native_extension(manifest)


def test_sidecar_bundle_rejects_incomplete_musl_native_pair(tmp_path: Path) -> None:
    musl = tmp_path / "musl-native.so"
    musl.write_bytes(b"\x7fELFmusl-native-fixture")
    with pytest.raises(ValueError, match="supplied together"):
        sidecar_runtime.build_sidecar_bundle(
            _bundle_setup(tmp_path), tmp_path / "bundles", musl_native_extension=musl
        )


# Runs the bundled entry point in a subprocess. Only the certified renderer and
# tokenizer are replaced, since they need private files. The real SDK sampler,
# drift policy, loopback sidecar and artifact writer run. The sampler is never
# called because the trajectory has no chat turns.
_BUNDLED_SERVE_DRIVER = """
import json
import os
import socket
import sys
from pathlib import Path

from training.examples.harbor_rl.tito import sidecar
from training.renderer.tito import registry as renderer_runtime


class UnusedRenderer:
    # Satisfies the SDK renderer protocol. A trajectory without turns renders nothing.
    def __init__(self, renderer_id):
        self.renderer_id = renderer_id

    def _unused(self, *_args, **_kwargs):
        raise AssertionError("a trajectory without turns must not render")

    render_conversation_tokens = parse_assistant = _unused
    render_contract_id = stop_sequences = _unused


bundle_root, run_root, spec_path = map(Path, sys.argv[1:4])
for name, relative in {
    "SIDECAR_CONTEXT_OVERFLOW_PATH": "context-budget-exhausted.json",
    "SIDECAR_ARTIFACT_PATH": "logs/trajectory.tito",
    "SIDECAR_ARTIFACT_MANIFEST_PATH": "logs/trajectory.json",
    "SIDECAR_DEBUG_ROOT": "logs/debug",
    "SIDECAR_FAILURE_ROOT": "logs/failures",
    "SIDECAR_COMPLETE_PATH": "logs/COMPLETE",
    "SIDECAR_FAILED_PATH": "logs/FAILED",
}.items():
    setattr(sidecar, name, str(run_root / relative))
sidecar.SIDECAR_BUNDLE_ROOT = str(bundle_root)
(run_root / "logs").mkdir(parents=True)
(run_root / "terminal.json").write_text(json.dumps({"status": "completed"}))
renderer_runtime._load_sidecar_tito_runtime = lambda path, name: (Path(path), UnusedRenderer(name))
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    os.environ[sidecar.SIDECAR_PORT_ENV] = str(listener.getsockname()[1])
os.environ[sidecar.SIDECAR_BIND_ADDRESS_ENV] = "127.0.0.1"
sys.argv = [
    "sidecar", "serve", "--spec", str(spec_path),
    "--endpoint", str(run_root / "endpoint.json"),
    "--terminal", str(run_root / "terminal.json"),
]
sidecar.main()
"""


def _cpu_launch_spec(tmp_path: Path, bundle: sidecar_runtime.TITOSidecarBundle) -> dict[str, Any]:
    setup = _setup(tmp_path)
    setup.sample_kwargs["include_routing_matrix"] = False
    spec = sidecar_runtime.build_launch_spec(
        setup,
        bundle,
        _tito(),
        call_classifier="tools_present",
        metadata={"task": "cpu"},
    )
    # Reserved port: building the sampler must not contact the deployment.
    return {
        **json.loads(sidecar_runtime.launch_spec_json(spec)),
        "inference_base_url": "http://127.0.0.1:9",
        "trajectory_id": "fixture-tree",
    }


@pytest.mark.parametrize("explicit_tree", [False, True])
def test_extracted_bundle_entrypoint_serves_a_tree_trajectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_tree: bool
) -> None:
    monkeypatch.setattr(sidecar_runtime, "_tito_renderer_extensions", lambda: ())
    bundle = sidecar_runtime.build_sidecar_bundle(_bundle_setup(tmp_path), tmp_path / "bundles")
    extracted = _extract_bundle(bundle, tmp_path / "extracted")
    run_root = tmp_path / "run"
    spec_path = tmp_path / "spec.json"
    spec = _cpu_launch_spec(tmp_path, bundle)
    if explicit_tree:
        spec["lineage_mode"] = "tree"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    subprocess.run(
        [sys.executable, "-c", _BUNDLED_SERVE_DRIVER, str(extracted), str(run_root), str(spec_path)],
        check=True,
        cwd=extracted,
        env=_bundle_env(extracted),
        timeout=120,
    )

    endpoint = json.loads((run_root / "endpoint.json").read_text(encoding="utf-8"))
    encoded = (run_root / "logs" / "trajectory.tito").read_bytes()
    manifest = json.loads((run_root / "logs" / "trajectory.json").read_text(encoding="utf-8"))
    artifact = TITOTrajectoryArtifact.unpack(encoded)
    assert (run_root / "logs" / "COMPLETE").read_text() == "complete\n"
    assert manifest["sha256"] == hashlib.sha256(encoded).hexdigest()
    assert manifest["bundle_digest"] == bundle.digest
    assert artifact.trajectory_id == endpoint["trajectory_id"] == manifest["trajectory_id"]
    assert artifact.status == "completed"
    assert artifact.lineage_mode == "tree"
    assert dict(artifact.metadata)["task"] == "cpu"


def test_extracted_bundle_entrypoint_rejects_a_legacy_lineage_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sidecar_runtime, "_tito_renderer_extensions", lambda: ())
    bundle = sidecar_runtime.build_sidecar_bundle(_bundle_setup(tmp_path), tmp_path / "bundles")
    extracted = _extract_bundle(bundle, tmp_path / "extracted")
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps({**_cpu_launch_spec(tmp_path, bundle), "lineage_mode": "linear"}),
        encoding="utf-8",
    )

    run_root = tmp_path / "run"
    result = subprocess.run(
        [sys.executable, "-c", _BUNDLED_SERVE_DRIVER, str(extracted), str(run_root), str(spec_path)],
        cwd=extracted,
        env=_bundle_env(extracted),
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode != 0
    assert (run_root / "logs" / "FAILED").is_file()
    assert "ValueError: TITO linear lineage has been retired" in result.stderr


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ({"schema_version": 3, "lineage_mode": "graph"}, "unsupported TITO lineage mode"),
        ({"schema_version": 3, "lineage_mode": None}, "unsupported TITO lineage mode"),
        ({"schema_version": 2}, "unsupported sidecar launch spec"),
        ({"schema_version": 3}, "requires a trajectory ID"),
    ],
)
def test_launch_spec_rejects_unsupported_values(tmp_path: Path, spec: dict, error: str) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        sidecar_runtime._load_launch_spec(spec_path)


def test_deep_swe_preparation_writes_reproducible_manifest(tmp_path) -> None:
    repository = tmp_path / "deep-swe"
    tasks = repository / "tasks"
    for name in ("task-a", "task-b"):
        task = tasks / name
        (task / "environment").mkdir(parents=True)
        (task / "task.toml").write_text(
            '[environment]\ndocker_image = "example@sha256:' + "0" * 64 + '"\n'
        )
        (task / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    subprocess.run(["git", "init", "-q", repository], check=True)
    subprocess.run(
        ["git", "-C", repository, "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(["git", "-C", repository, "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", repository, "add", "."], check=True)
    subprocess.run(["git", "-C", repository, "commit", "-qm", "fixture"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            repository,
            "remote",
            "add",
            "origin",
            "https://github.com/datacurve-ai/deep-swe.git",
        ],
        check=True,
    )

    manifest_path = tmp_path / "manifest.json"
    manifest = prepare_harbor_tasks(
        repository / "tasks",
        tmp_path / "prepared",
        manifest_path,
        prepare_tasks=partial(prepare_opencode_tasks.prepare, version=DEFAULT_OPENCODE_VERSION),
        harness={"name": "opencode", "version": DEFAULT_OPENCODE_VERSION},
        source_manifest=inspect_deep_swe(repository),
    )
    persisted = json.loads(manifest_path.read_text())
    assert persisted == manifest
    assert persisted["task_count"] == 2
    assert persisted["tasks"] == ["task-a", "task-b"]
    assert persisted["source"]["remote"].endswith("datacurve-ai/deep-swe.git")
    assert set(persisted["source_sha256"]) == {"task-a", "task-b"}
    assert set(persisted["prepared_sha256"]) == {"task-a", "task-b"}


def test_training_entry_has_no_central_gateway_configuration(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--base-model",
            "accounts/example/models/policy",
            "--tokenizer-model",
            "zai-org/GLM-5.2",
            "--training-shape-id",
            "accounts/example/trainingShapes/test",
            "--renderer-name",
            "glm_moe_dsa_preserve_thinking",
            "--tito-prompt-mode",
            "incremental",
            "--deployment-id",
            "existing-deployment",
            "--max-concurrent-trials",
            "32",
            "--harbor-environment",
            "e2b",
            "--evaluation-task",
            "task-a",
            "--evaluation-task",
            "task-b",
            "--evaluation-every",
            "5",
            "--evaluation-concurrency",
            "8",
        ],
    )
    args = opencode_train.parse_args()
    assert args.deployment_id == "existing-deployment"
    assert args.max_concurrent_trials == 32
    assert args.harbor_environment == "e2b"
    assert args.evaluation_task == ["task-a", "task-b"]
    assert args.evaluation_every == 5
    assert args.evaluation_concurrency == 8
    factory = opencode_train.rollout_fn_factory(args, Path("/runs/example"))
    harbor = factory.keywords["harbor"]
    assert factory.keywords["version"] == DEFAULT_OPENCODE_VERSION
    assert harbor.tito.prompt_mode == "incremental"
    assert harbor.environment == "e2b"
    assert harbor.trials_dir is None
    assert harbor.max_concurrent_trials == 32
    assert harbor.tito.bundle_root == Path("/runs/example/sidecar-bundles")
    assert not any(
        name.startswith("tito_") and "gateway" in name for name in vars(args)
    )


def test_sampling_entry_uses_existing_deployment_without_training_shape(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--sampling-only",
            "--base-model",
            "accounts/example/models/policy",
            "--tokenizer-model",
            "zai-org/GLM-5.2",
            "--renderer-name",
            "glm_moe_dsa_preserve_thinking",
            "--deployment-id",
            "accounts/example/deployments/policy",
            "--harbor-trials-dir",
            "./trials",
            "--harbor-task",
            "task-a",
            "--harbor-task",
            "task-b",
        ],
    )
    args = opencode_train.parse_args()
    assert args.sampling_only is True
    assert args.training_shape_id is None
    assert args.harbor_task == ["task-a", "task-b"]


def test_load_harbor_rows_preserves_requested_task_order(monkeypatch, tmp_path) -> None:
    class FakeTaskConfig:
        def __init__(self, name: str) -> None:
            self.name = name

        def get_task_id(self):
            return SimpleNamespace(get_name=lambda: self.name)

        def model_dump(self, *, mode: str):
            assert mode == "json"
            return {"name": self.name}

    class FakeDatasetConfig:
        def __init__(self, **kwargs) -> None:
            assert kwargs["task_names"] == ["task-b", "task-a"]

        async def get_task_configs(self):
            return [FakeTaskConfig("task-a"), FakeTaskConfig("task-b")]

    monkeypatch.setattr(
        harbor_adapter,
        "_require_harbor",
        lambda: SimpleNamespace(DatasetConfig=FakeDatasetConfig),
    )
    rows = asyncio.run(
        harbor_adapter.load_harbor_rows_async(
            tmp_path,
            task_names=["task-b", "task-a"],
        )
    )
    assert [row["task_name"] for row in rows] == ["task-b", "task-a"]


def test_sampling_only_builds_rollout_setup_without_trainer(
    monkeypatch, tmp_path
) -> None:
    captured: dict[str, Any] = {}

    class Sampler:
        def __init__(self, **kwargs) -> None:
            captured["sampler_kwargs"] = kwargs
            captured["sampler_closed"] = False

        def close(self) -> None:
            captured["sampler_closed"] = True

    monkeypatch.setenv("FIREWORKS_API_KEY", "deployment-key")
    def load_tokenizer(*args: Any, base_model: str | None = None) -> object:
        assert base_model == "accounts/example/models/policy"
        return object()

    monkeypatch.setattr(recipe_common, "load_tokenizer", load_tokenizer)
    monkeypatch.setattr(recipe_common, "DeploymentSampler", Sampler)

    async def rollout_fn(*_args, **_kwargs):
        return None

    def make_rollout(setup):
        captured["setup"] = setup
        return rollout_fn

    async def evaluate(fn, rows, **kwargs):
        captured["rollout_fn"] = fn
        captured["rows"] = rows
        captured["evaluate_kwargs"] = kwargs
        return {"sampling/attempted_trajectories": 1}

    async def close(fn):
        captured["closed"] = fn

    monkeypatch.setattr(recipe_common, "evaluate_rows", evaluate)
    monkeypatch.setattr(recipe_common, "close_rollout_fn", close)
    with recipe_common.deployment_rollout_setup(
        base_model="accounts/example/models/policy",
        deployment_id="accounts/example/deployments/policy",
        tokenizer_model="tokenizer",
        tokenizer_revision=None,
        max_completion_tokens=1024,
        max_seq_len=4096,
        temperature=1.0,
        sample_timeout=6900,
        completions_per_prompt=1,
    ) as setup:
        metrics = recipe_common.score_rows(
            make_rollout,
            setup,
            [{"task_name": "task-a"}],
            completions_per_prompt=1,
            max_concurrency=None,
        )
        assert captured["sampler_closed"] is False

    assert metrics == {"sampling/attempted_trajectories": 1}
    setup = captured["setup"]
    assert setup.model == "accounts/example/deployments/policy"
    assert isinstance(setup.sampler, Sampler)
    assert captured["sampler_kwargs"]["model"] == setup.model
    assert captured["sampler_closed"] is True
    assert setup.sample_kwargs["max_seq_len"] == 4096
    assert setup.sample_kwargs["top_k"] == 0
    assert "include_routing_matrix" not in setup.sample_kwargs
    assert captured["evaluate_kwargs"]["max_concurrency"] is None
    assert captured["closed"] is rollout_fn


def test_context_limit_is_shared_by_inference_and_training_retention(
    monkeypatch, tmp_path
) -> None:
    setup = _setup(tmp_path)
    _patch_runner(monkeypatch, tmp_path)
    runner = rollout.make_rollout_fn(setup, harbor=_harbor(tmp_path))
    assert setup.sample_kwargs["max_seq_len"] == 4096
    assert runner._context_limit == 4096


@pytest.mark.parametrize("configured,expected", [(None, "1.1"), ("", "1.1"), ("1.1", "1.1"), ("2", "2")])
def test_e2b_transport_default_and_explicit_override(monkeypatch, tmp_path, configured, expected) -> None:
    monkeypatch.setattr(e2b_config, "require_e2b_versions", lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "e2b.connection_config",
        SimpleNamespace(resolve_http_version=lambda: os.environ["E2B_HTTP_VERSION"]),
    )
    monkeypatch.delenv("E2B_HTTP_VERSION", raising=False)
    if configured is not None:
        monkeypatch.setenv("E2B_HTTP_VERSION", configured)
    _patch_runner(monkeypatch, tmp_path)
    runner = rollout.make_rollout_fn(_setup(tmp_path), harbor=_harbor(tmp_path, environment="e2b"))
    assert runner._e2b_http_version == expected
    assert os.environ["E2B_HTTP_VERSION"] == expected


def test_docker_does_not_configure_e2b_transport(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("E2B_HTTP_VERSION", raising=False)
    _patch_runner(monkeypatch, tmp_path)
    runner = rollout.make_rollout_fn(_setup(tmp_path), harbor=_harbor(tmp_path))
    assert runner._e2b_http_version is None
    assert "E2B_HTTP_VERSION" not in os.environ


def test_invalid_e2b_transport_fails_before_bundle_or_sandbox_io(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("E2B_HTTP_VERSION", "invalid")
    with pytest.raises(e2b_config.UserConfigError, match="E2B_HTTP_VERSION"):
        rollout.make_rollout_fn(_setup(tmp_path), harbor=_harbor(tmp_path, environment="e2b"))


def test_unsupported_e2b_sdk_does_not_claim_transport_selection(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(e2b_config, "version", lambda name: {"harbor": "0.21.0", "e2b": "2.55.0"}[name])
    e2b_config.require_e2b_versions.cache_clear()
    monkeypatch.delenv("E2B_HTTP_VERSION", raising=False)
    with pytest.raises(e2b_config.UserConfigError, match="requires Harbor 0.21.0 and E2B 2.62.0"):
        rollout.make_rollout_fn(_setup(tmp_path), harbor=_harbor(tmp_path, environment="e2b"))
    assert "E2B_HTTP_VERSION" not in os.environ


@pytest.mark.parametrize("http_version", ["1.1", "2"])
def test_installed_e2b_sdk_reads_the_selected_environment(monkeypatch: pytest.MonkeyPatch, http_version: str) -> None:
    config = pytest.importorskip("e2b.connection_config")

    monkeypatch.setenv("E2B_HTTP_VERSION", http_version)
    assert config.resolve_http_version() == http_version


def test_full_sequence_router_replay_enables_incremental_prompt_capture(monkeypatch, tmp_path) -> None:
    setup = _setup(tmp_path)
    setup.sample_kwargs["echo"] = True
    _patch_runner(monkeypatch, tmp_path)
    setup.sampler = SimpleNamespace(r3_store_id="shared-test")
    rollout.make_rollout_fn(setup, harbor=_harbor(tmp_path))
    spec = sidecar_runtime.build_launch_spec(
        setup,
        _fake_bundle(tmp_path / "launch"),
        _tito(),
        call_classifier="all_policy",
        metadata={},
    )
    assert spec.r3_store_id == "shared-test"
    assert spec.sampling_defaults["incremental_prompt_routing"] is True


def test_opencode_classifier_contract_rejects_unpinned_versions(
    monkeypatch, tmp_path
) -> None:
    setup = _setup(tmp_path)
    _patch_runner(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="classifier-certified version"):
        rollout.make_rollout_fn(
            setup, harbor=_harbor(tmp_path), version="future-version"
        )


def test_launch_spec_carries_limits_and_debug_without_runtime_aliases(tmp_path) -> None:
    setup = _setup(tmp_path)
    spec = sidecar_runtime.build_launch_spec(
        setup,
        _fake_bundle(tmp_path / "bundle"),
        _tito(debug_enabled=True, prompt_mode="incremental"),
        call_classifier="tools_present",
        metadata={"member": 3},
    )
    value = json.loads(sidecar_runtime.launch_spec_json(spec))
    assert value["max_context_tokens"] == 4096
    assert value["max_output_tokens"] == 128
    assert value["trajectory_metadata"] == {"member": 3}
    assert value["debug_enabled"] is True
    assert value["prompt_mode"] == "incremental"
    assert "gateway" not in json.dumps(value).lower()


def test_launch_spec_defaults_to_full_history_without_a_lineage_setting(tmp_path) -> None:
    setup = _setup(tmp_path)

    spec = sidecar_runtime.build_launch_spec(
        setup,
        _fake_bundle(tmp_path / "bundle"),
        _tito(),
        call_classifier="tools_present",
        metadata={},
    )

    assert spec.prompt_mode == "full_history"
    assert "lineage_mode" not in json.loads(sidecar_runtime.launch_spec_json(spec))


def test_chat_outcome_records_and_clears_context_overflow(monkeypatch, tmp_path) -> None:
    marker = tmp_path / "context-overflow.json"
    monkeypatch.setattr(sidecar_runtime, "SIDECAR_CONTEXT_OVERFLOW_PATH", str(marker))

    sidecar_runtime._record_context_outcome("tito_context_overflow")
    assert json.loads(marker.read_text()) == {"reason": "context_budget_exhausted"}
    sidecar_runtime._record_context_outcome("invalid_api_key")
    assert json.loads(marker.read_text()) == {"reason": "context_budget_exhausted"}
    sidecar_runtime._record_context_outcome("tito_request_not_allowed")
    assert marker.is_file()
    sidecar_runtime._record_context_outcome(None)
    assert not marker.exists()


def test_quiesce_harness_rejects_multiline_process_signature() -> None:
    with pytest.raises(ValueError, match="single line"):
        asyncio.run(
            quiesce_harness_process(
                object(),
                process_pattern="mini-swe-agent\nother-process",
            )
        )


def test_moe_sampling_only_sidecar_starts_and_closes_on_trajectory_failure(
    monkeypatch, tmp_path
) -> None:
    from training.examples.harbor_rl.tito import _ingress
    from training.renderer.tito import registry as renderer_runtime

    bundle_root = tmp_path / "bundle"
    bundle = _fake_bundle(bundle_root)
    (bundle_root / "manifest.json").write_text(
        json.dumps({"sha256": bundle.digest}), encoding="utf-8"
    )
    spec_path = tmp_path / "spec.json"

    class FakeSampler:
        instance = None

        def __init__(self, **_kwargs):
            self.closed = False
            type(self).instance = self

        def close(self) -> None:
            self.closed = True

    class FakeSidecar:
        instance = None

        @classmethod
        def from_deployment_sampler(cls, *_args, **kwargs):
            assert kwargs["on_chat_outcome"] is sidecar_runtime._record_context_outcome
            assert kwargs["prompt_mode"] == "full_history"
            assert kwargs["bind_address"] == "127.0.0.1"
            sidecar_policies.append(kwargs["default_drift_policy"])
            instance = cls()
            FakeSidecar.instance = instance
            return instance

        async def start(self, port: int) -> None:
            assert port == 18790
            self.started = True

        async def create_trajectory_async(self, **_kwargs):
            raise RuntimeError("trajectory setup failed")

        async def close(self) -> None:
            self.closed = True

    import fireworks.training.sdk as training_sdk

    original_policy = training_sdk.TrajectoryDriftPolicy
    policy_requests: list[dict[str, Any]] = []
    built_policies: list[Any] = []
    sidecar_policies: list[Any] = []

    def record_policy(**kwargs: Any) -> Any:
        policy_requests.append(kwargs)
        policy = original_policy(**kwargs)
        built_policies.append(policy)
        return policy

    monkeypatch.setattr(training_sdk, "TrajectoryDriftPolicy", record_policy)

    monkeypatch.setenv("FIREWORKS_API_KEY", "deployment-key")
    monkeypatch.setattr(recipe_common, "load_tokenizer", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(recipe_common, "DeploymentSampler", FakeSampler)
    monkeypatch.setattr(training_sdk.FireworksClient, "model_is_moe", lambda *_args: True)
    monkeypatch.setattr(sidecar_runtime, "SIDECAR_BUNDLE_ROOT", str(bundle_root))
    monkeypatch.setenv(sidecar_runtime.SIDECAR_BIND_ADDRESS_ENV, "127.0.0.1")
    monkeypatch.setenv(sidecar_runtime.SIDECAR_PORT_ENV, "18790")
    monkeypatch.setattr(training_sdk, "DeploymentSampler", FakeSampler)
    monkeypatch.setattr(_ingress, "HarborTITOSidecar", FakeSidecar)
    monkeypatch.setattr(
        renderer_runtime,
        "_load_sidecar_tito_runtime",
        lambda _path, _name: (object(), object()),
    )

    with recipe_common.deployment_rollout_setup(
        base_model="accounts/example/models/moe-policy",
        deployment_id="accounts/example/deployments/policy",
        tokenizer_model="tokenizer",
        tokenizer_revision=None,
        max_completion_tokens=1024,
        max_seq_len=4096,
        temperature=1.0,
        sample_timeout=60,
        completions_per_prompt=1,
    ) as setup:
        spec = sidecar_runtime.build_launch_spec(
            setup, bundle, _tito(), call_classifier="tools_present", metadata={}
        )
        launch = json.loads(sidecar_runtime.launch_spec_json(spec))
        launch["trajectory_id"] = "fixture-moe"
        spec_path.write_text(json.dumps(launch), encoding="utf-8")

    with pytest.raises(RuntimeError, match="trajectory setup failed"):
        asyncio.run(sidecar_runtime.serve(
            spec_path,
            endpoint_path=tmp_path / "endpoint.json",
            terminal_path=tmp_path / "terminal.json",
        ))
    assert FakeSidecar.instance.started
    assert FakeSidecar.instance.closed
    assert FakeSampler.instance.closed
    # Checked after serve() so a missing or failed policy check cannot be
    # hidden by the expected RuntimeError.
    assert len(policy_requests) == len(built_policies) == len(sidecar_policies) == 1
    assert "lineage_mode" not in policy_requests[0]
    assert sidecar_policies[0] is built_policies[0]


def test_agents_write_only_the_loopback_trajectory_endpoint(tmp_path) -> None:
    pytest.importorskip("harbor")
    from training.examples.harbor_rl.harnesses.opencode.agent import ConfigurableOpenCode
    from training.examples.harbor_rl.harnesses.pi.agent import ConfigurablePi

    shared = {
        "logs_dir": tmp_path,
        "context_limit": 4096,
        "output_limit": 1024,
        "tool_timeout_seconds": 600,
    }
    agents = (
        ConfigurableOpenCode(**shared, version=DEFAULT_OPENCODE_VERSION),
        ConfigurablePi(**shared, version="0.84.2"),
    )

    class Environment:
        def __init__(self) -> None:
            self.default_user = None
            self.commands: list[str] = []
            self.uploads: dict[str, str] = {}

        async def exec(self, *, command, **_kwargs):
            self.commands.append(command)
            return SimpleNamespace(return_code=0, stdout="", stderr="")

        async def upload_file(self, source, target):
            self.uploads[str(target)] = Path(source).read_text(encoding="utf-8")

    for agent in agents:
        environment = Environment()
        agent._policy_base_url = "http://127.0.0.1:4567/trajectories/trajectory-1/v1"
        agent._policy_api_key = "trajectory-key"
        if isinstance(agent, ConfigurableOpenCode):
            asyncio.run(agent._write_config(environment, env=agent._agent_env()))
        else:
            asyncio.run(agent._write_config(environment))
        uploaded = "\n".join(environment.uploads.values())
        commands = "\n".join(environment.commands)
        assert "127.0.0.1:4567/trajectories/trajectory-1/v1" in uploaded
        assert "trajectory-key" in uploaded
        assert "host.docker.internal" not in uploaded
        assert "gateway.example" not in uploaded
        assert "trajectory-key" not in commands
        assert "127.0.0.1:4567/trajectories/trajectory-1/v1" not in commands
        if isinstance(agent, ConfigurableOpenCode):
            assert "@opencode-ai/plugin" in uploaded


def test_opencode_disables_unrelated_remote_bootstrap_requests(tmp_path) -> None:
    pytest.importorskip("harbor")
    from training.examples.harbor_rl.harnesses.opencode.agent import ConfigurableOpenCode

    agent = ConfigurableOpenCode(
        logs_dir=tmp_path,
        context_limit=4096,
        output_limit=1024,
        tool_timeout_seconds=600,
        extra_env={"CUSTOM": "preserved"},
        version=DEFAULT_OPENCODE_VERSION,
    )
    agent._policy_base_url = "http://127.0.0.1:4567/trajectories/t/v1"
    agent._policy_api_key = "key"
    env = agent._agent_env()
    assert env["OPENCODE_DISABLE_MODELS_FETCH"] == "1"
    assert env["OPENCODE_DISABLE_AUTOUPDATE"] == "1"
    assert env["CUSTOM"] == "preserved"
    assert agent._policy_config()["snapshot"] is False
    assert agent._policy_config()["agent"]["title"]["disable"] is True
    assert agent._policy_config()["tools"] == {"task": False}
    model = agent._policy_config()["provider"]["fireworks-rl"]["models"]["policy"]
    assert model["interleaved"] == {"field": "reasoning_content"}


def test_pi_preserves_empty_reasoning_on_assistant_replay(tmp_path) -> None:
    pytest.importorskip("harbor")
    from training.examples.harbor_rl.harnesses.pi.agent import ConfigurablePi

    agent = ConfigurablePi(
        logs_dir=tmp_path,
        context_limit=4096,
        output_limit=1024,
        tool_timeout_seconds=600,
        version="0.84.2",
    )
    model = agent._models()["providers"]["fireworks-tito"]["models"][0]
    assert model["compat"]["requiresReasoningContentOnAssistantMessages"] is True


def test_pi_textworld_profile_disables_builtin_tools(tmp_path) -> None:
    pytest.importorskip("harbor")
    from training.examples.harbor_rl.harnesses.pi.agent import ConfigurablePi

    agent = ConfigurablePi(
        logs_dir=tmp_path,
        context_limit=4096,
        output_limit=1024,
        tool_timeout_seconds=120,
        tool_profile="textworld",
        version="0.84.2",
    )

    assert agent._settings()["defaultTools"] == []
    assert agent._tool_profile == "textworld"


@pytest.mark.parametrize(
    ("module_name", "class_name", "version"),
    [
        (
            "training.examples.harbor_rl.harnesses.opencode.agent",
            "ConfigurableOpenCode",
            DEFAULT_OPENCODE_VERSION,
        ),
        ("training.examples.harbor_rl.harnesses.pi.agent", "ConfigurablePi", "0.84.2"),
    ],
)
def test_agent_command_leaves_context_checks_to_the_runtime(
    monkeypatch,
    tmp_path,
    module_name,
    class_name,
    version,
) -> None:
    pytest.importorskip("harbor")
    module = importlib.import_module(module_name)
    agent_type = getattr(module, class_name)
    agent = agent_type(
        logs_dir=tmp_path,
        context_limit=4096,
        output_limit=1024,
        tool_timeout_seconds=600,
        version=version,
    )
    commands: list[str] = []
    terminal_states: list[str] = []

    async def write_config(*_args, **_kwargs):
        return None

    async def exec_as_agent(_environment, *, command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def exec_harness(executor, environment, *, command, **kwargs):
        return await executor(environment, command=command, **kwargs)

    async def terminalize(_environment, *, status, reason=None):
        del reason
        terminal_states.append(status)

    monkeypatch.setattr(module, "exec_harness", exec_harness)
    monkeypatch.setattr(agent, "_write_config", write_config)
    monkeypatch.setattr(agent, "exec_as_agent", exec_as_agent)
    async def context_exhausted(_environment):
        return False

    agent._bind_policy_runtime(SimpleNamespace(
        context_exhausted=context_exhausted, terminalize=terminalize,
    ))

    asyncio.run(
        agent_type.run.__wrapped__(
            agent,
            "solve the task",
            object(),
            object(),
        )
    )

    assert len(commands) == 1
    assert sidecar_runtime.SIDECAR_CONTEXT_OVERFLOW_PATH not in commands[0]
    assert terminal_states == ["completed"]


def test_four_same_prompt_rollouts_build_four_independent_attempt_specs(
    monkeypatch, tmp_path
) -> None:
    setup = _setup(tmp_path)
    specs: list[dict[str, Any]] = []

    async def run_trial(**kwargs):
        specs.append(json.loads(kwargs["sidecar_launch_spec"]))
        member = specs[-1]["trajectory_metadata"]["rollout_member_index"]
        return _materialized(kwargs, _outcome(artifact=_artifact(f"trajectory-{member}")))

    _patch_runner(monkeypatch, tmp_path, run_trial)
    monkeypatch.setattr(tito_rollout, "materialize_tito_trajectory", _sample_rollout)
    runner = rollout.make_rollout_fn(setup, harbor=_harbor(tmp_path))
    runner._trial_start_interval_seconds = 0

    async def exercise():
        return await asyncio.gather(
            *(
                runner({"task_name": "same-task"}, cursor_index=7, sample_index=member)
                for member in range(4)
            )
        )

    results = asyncio.run(exercise())
    assert all(result is not None for result in results)
    assert len(specs) == 4
    metadata = [spec["trajectory_metadata"] for spec in specs]
    assert {item["rollout_member_index"] for item in metadata} == set(range(4))
    assert {item["rollout_group_id"] for item in metadata} == {
        "harbor-opencode:same-task:0:7"
    }
    assert {spec["bundle_digest"] for spec in specs} == {"a" * 64}
    assert all("parent" not in item and "branch" not in item for item in metadata)
    assert sorted(result.run_id for result in results) == [
        f"harbor-opencode:same-task:0:7:{member}" for member in range(4)
    ]


@pytest.mark.parametrize(
    "environment, expected_pace_calls", [("docker", 1), ("e2b", 0)]
)
def test_only_local_docker_trial_starts_are_paced(
    monkeypatch, tmp_path, environment, expected_pace_calls
) -> None:
    setup = _setup(tmp_path)
    if environment == "e2b":
        monkeypatch.setattr(e2b_config, "require_e2b_versions", lambda: None)
        monkeypatch.setenv("E2B_HTTP_VERSION", "1.1")
        monkeypatch.setitem(
            sys.modules,
            "e2b.connection_config",
            SimpleNamespace(resolve_http_version=lambda: "1.1"),
        )

    async def run_trial(**_kwargs):
        return _outcome(environment_type=environment)

    _patch_runner(monkeypatch, tmp_path, run_trial)
    runner = rollout.make_rollout_fn(
        setup, harbor=_harbor(tmp_path, environment=environment)
    )
    pace_calls = 0

    async def pace():
        nonlocal pace_calls
        pace_calls += 1

    monkeypatch.setattr(runner, "_pace_trial_start", pace)
    asyncio.run(runner._run_trial(task_name="task", retry_index=0))
    assert pace_calls == expected_pace_calls


def test_recoverable_attempt_gets_a_fresh_sidecar_spec(monkeypatch, tmp_path) -> None:
    setup = _setup(tmp_path)
    specs: list[dict[str, Any]] = []

    async def run_trial(**kwargs):
        specs.append(json.loads(kwargs["sidecar_launch_spec"]))
        if len(specs) == 1:
            raise RecoverableRolloutError("temporary")
        return _materialized(kwargs, _outcome(artifact=_artifact("trajectory-retry")))

    async def no_retry_delay(_delay: float) -> None:
        return None

    _patch_runner(monkeypatch, tmp_path, run_trial)
    monkeypatch.setattr(tito_rollout.asyncio, "sleep", no_retry_delay)
    monkeypatch.setattr(tito_rollout, "materialize_tito_trajectory", _sample_rollout)
    runner = rollout.make_rollout_fn(setup, harbor=_harbor(tmp_path, rollout_retries=1))
    runner._trial_start_interval_seconds = 0
    result = asyncio.run(runner({"task_name": "task"}))
    assert result is not None
    assert result.metadata["tito_retry_index"] == 1
    assert [item["trajectory_metadata"]["retry_index"] for item in specs] == [0, 1]


def test_opencode_temporary_trial_survives_through_adapter_metrics(
    monkeypatch, tmp_path
) -> None:
    setup = _setup(tmp_path)

    async def run_trial(**kwargs):
        # The runner owns this temporary root, so no receipt is published.
        assert kwargs["retain_compact_artifact"] is False
        trial_path = Path(kwargs["trials_dir"]) / "trial-example"
        agent_path = trial_path / "agent"
        agent_path.mkdir(parents=True)
        (agent_path / "events.txt").write_text(
            json.dumps(
                {
                    "type": "tool_use",
                    "part": {
                        "tool": "bash",
                        "callID": "call-1",
                        "state": {"error": "command timed out"},
                    },
                }
            ),
            encoding="utf-8",
        )
        outcome = replace(
            _outcome(artifact=_artifact("trajectory-with-timeout")),
            trial_path=trial_path,
        )
        return _materialized(kwargs, outcome)

    _patch_runner(monkeypatch, tmp_path, run_trial)
    monkeypatch.setattr(tito_rollout, "materialize_tito_trajectory", _sample_rollout)
    runner = rollout.make_rollout_fn(
        setup, harbor=_harbor(tmp_path, trials_dir=None, rollout_retries=0)
    )
    runner._trial_start_interval_seconds = 0
    result = asyncio.run(runner({"task_name": "task"}))
    assert result is not None
    assert result.metadata["harness_tool_timeout_count"] == 1
    assert result.metadata["tito_harness"] == "opencode"


def test_harness_trial_paths_expand_user(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _patch_runner(monkeypatch, tmp_path)
    for module in (rollout, pi_rollout, mini_swe_rollout):
        runner = module.make_rollout_fn(
            _setup(tmp_path), harbor=_harbor(tmp_path, trials_dir="~/tito-trials")
        )
        assert runner._trials_dir == tmp_path / "tito-trials"


def test_harness_trial_paths_honor_yaml_default(monkeypatch, tmp_path) -> None:
    _patch_runner(monkeypatch, tmp_path)
    for module in (rollout, pi_rollout, mini_swe_rollout):
        harbor = _harbor(
            tmp_path,
            trials_dir=None,
            trial_config={"trials_dir": str(tmp_path / "yaml-trials")},
        )
        runner = module.make_rollout_fn(_setup(tmp_path), harbor=harbor)
        assert runner._trials_dir == tmp_path / "yaml-trials"


def _install_fake_e2b_rate_limit_exception(monkeypatch) -> None:
    real_import_module = harbor_adapter.importlib.import_module

    class RateLimitException(Exception):
        pass

    def import_module(name: str):
        if name == "e2b.exceptions":
            return SimpleNamespace(RateLimitException=RateLimitException)
        return real_import_module(name)

    monkeypatch.setattr(harbor_adapter.importlib, "import_module", import_module)


@pytest.mark.parametrize(
    "error",
    [
        RecoverableRolloutError("temporary provider failure"),
        ValueError("invalid trajectory contract"),
    ],
)
@pytest.mark.parametrize("module", [mini_swe_rollout, pi_rollout])
def test_harness_rollout_forwards_retry_contract_and_isolates_attempt_errors(
    monkeypatch, tmp_path, error, module
) -> None:
    _install_fake_e2b_rate_limit_exception(monkeypatch)
    setup = _setup(tmp_path)
    harbor = _harbor(
        tmp_path,
        rollout_retries=0,
        reward_key="partial",
        retry_include_exceptions=harbor_adapter.DEFAULT_HARBOR_RETRYABLE_EXCEPTIONS
        | {"RateLimitException"},
    )
    seen: dict[str, Any] = {}

    async def run_trial(**kwargs):
        seen.update(kwargs)
        raise error

    _patch_runner(monkeypatch, tmp_path, run_trial)
    runner = module.make_rollout_fn(setup, harbor=harbor)

    assert asyncio.run(runner({"task_name": "example"})) is None
    assert seen["reward_key"] == "partial"
    assert seen["retry_include_exceptions"] == frozenset(
        harbor_adapter.DEFAULT_HARBOR_RETRYABLE_EXCEPTIONS | {"RateLimitException"}
    )
    assert seen["artifact_processor"] is not None


def test_harness_trial_kwargs_carry_adapter_contract(monkeypatch, tmp_path) -> None:
    seen: list[dict[str, Any]] = []

    async def run_trial(**kwargs):
        seen.append(kwargs)
        raise RecoverableRolloutError("stop after one attempt")

    _patch_runner(monkeypatch, tmp_path, run_trial)
    harbor = _harbor(tmp_path, rollout_retries=0)
    for module, settings in (
        (pi_rollout, {"tool_profile": "textworld"}),
        (mimoagent_rollout, {"arm": "cc"}),
    ):
        runner = module.make_rollout_fn(_setup(tmp_path), harbor=harbor, **settings)
        assert asyncio.run(runner({"task_name": "t"})) is None
    assert seen[0]["tool_profile"] == "textworld"
    assert seen[0]["retain_compact_artifact"] is True
    assert seen[0]["agent_provider"] == "fireworks-tito"
    assert seen[1]["agent_extra_kwargs"] == {"arm": "cc"}
    assert seen[1]["agent_provider"] == "openai"


@pytest.mark.parametrize(
    ("module", "settings"),
    [
        (pi_rollout, {}),
        (mimoagent_rollout, {"arm": "bash"}),
        (mimoagent_rollout, {"arm": "cc"}),
    ],
)
@pytest.mark.parametrize("reward", [0.0, 0.75, 1.0])
def test_harness_evaluation_uses_verifier_reward_without_trainable_artifact(
    monkeypatch, tmp_path, module, settings, reward
) -> None:
    setup = _setup(tmp_path)
    seen: dict[str, Any] = {}

    async def run_trial(**kwargs):
        seen.update(kwargs)
        outcome = replace(
            _outcome(reward=reward),
            trajectory_artifact=None,
            exception_type="NonZeroAgentExitCodeError",
            phase_timings={"trial_wall_seconds": 2.5},
        )
        return _materialized(kwargs, outcome)

    _patch_runner(monkeypatch, tmp_path, run_trial)
    runner = module.make_rollout_fn(
        setup, harbor=_harbor(tmp_path, rollout_retries=0), **settings
    )
    result = asyncio.run(runner({"task_name": "example"}, evaluation=True, reward_only=True))

    assert result is not None
    assert result.segments[0].reward == reward
    assert result.segments[0].loss_mask == []
    assert result.metadata["reward_only"] is True
    assert result.metadata["tito_metrics"]["tito/trial/trial_wall_seconds_count"] == 1
    assert result.metadata["tito_metrics"]["tito/trial/trial_wall_seconds_sum"] == 2.5
    assert result.metadata["task_name"] == "example"
    assert result.metadata["harbor_exception_type"] == "NonZeroAgentExitCodeError"
    assert seen["require_trajectory_artifact"] is False
    assert seen["artifact_processor"] is None


@pytest.mark.parametrize("arm", ["bash", "cc"])
def test_mimo_training_still_rejects_missing_trainable_artifact(
    monkeypatch, tmp_path, arm
) -> None:
    seen: dict[str, Any] = {}

    async def run_trial(**kwargs):
        seen.update(kwargs)
        return _materialized(
            kwargs, replace(_outcome(reward=1.0), trajectory_artifact=None)
        )

    _patch_runner(monkeypatch, tmp_path, run_trial)
    runner = mimoagent_rollout.make_rollout_fn(
        _setup(tmp_path), harbor=_harbor(tmp_path, rollout_retries=0), arm=arm
    )
    assert asyncio.run(runner({"task_name": "example"}, evaluation=False)) is None
    assert seen["require_trajectory_artifact"] is True
    assert seen["artifact_processor"] is not None


@pytest.mark.parametrize(
    ("module", "settings"),
    [
        (pi_rollout, {}),
        (mimoagent_rollout, {"arm": "bash"}),
        (mimoagent_rollout, {"arm": "cc"}),
    ],
)
def test_reward_only_evaluation_does_not_invent_a_missing_score(
    monkeypatch, tmp_path, module, settings
) -> None:
    async def run_trial(**kwargs):
        outcome = replace(_outcome(), reward=None, rewards={}, trajectory_artifact=None)
        return _materialized(kwargs, outcome)

    _patch_runner(monkeypatch, tmp_path, run_trial)
    runner = module.make_rollout_fn(
        _setup(tmp_path), harbor=_harbor(tmp_path, rollout_retries=0), **settings
    )
    assert asyncio.run(runner({"task_name": "example"}, evaluation=True, reward_only=True)) is None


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


def _fake_harbor():
    return SimpleNamespace(
        EnvironmentType=_EnvironmentType,
        TrialConfig=_Config,
        TrialEvent=SimpleNamespace(AGENT_END="agent-end", CANCEL="cancel"),
    )


@pytest.mark.parametrize("environment", ["docker", "e2b"])
def test_trial_config_only_exposes_agent_controls(tmp_path, environment) -> None:
    stage = (
        {"docker_stage": _docker_stage(tmp_path)}
        if environment == "docker"
        else {"e2b_stage": SimpleNamespace(template="pinned", verifier_template=None)}
    )
    config = harbor_adapter._build_trial_config(
        _fake_harbor(),
        template={"environment": {"type": "docker"}},
        task_config={"path": "/tasks/example"},
        run_id="run",
        trials_dir=tmp_path,
        harbor_environment=environment,
        context_limit=4096,
        output_limit=1024,
        agent_import_path=OPENCODE_HARBOR_IMPORT_PATH,
        agent_version=DEFAULT_OPENCODE_VERSION,
        **stage,
    )
    assert config.environment.type is None
    assert f"sandboxes.{environment}.isolated" in config.environment.import_path
    assert config.environment.delete
    assert not getattr(config.environment, "extra_allowed_hosts", [])
    assert not getattr(config.agent, "extra_allowed_hosts", [])
    assert set(config.agent.kwargs) == {"context_limit", "output_limit", "tool_timeout_seconds", "version"}
    assert not hasattr(config, "artifacts")


def _docker_stage(tmp_path):
    return SimpleNamespace(
        environment_import_path="training.examples.harbor_rl.sandboxes.docker.isolated:Fixture",
        overlay=tmp_path / "compose.json",
        build_task_image=False,
        separate_verifier=False,
    )


def _extra_kwargs_trial_config(tmp_path, agent_extra_kwargs):
    return harbor_adapter._build_trial_config(
        _fake_harbor(),
        template={"environment": {"type": "docker"}},
        task_config={"path": "/tasks/example"},
        run_id="run",
        trials_dir=tmp_path,
        harbor_environment="docker",
        docker_stage=_docker_stage(tmp_path),
        context_limit=4096,
        output_limit=1024,
        agent_import_path=OPENCODE_HARBOR_IMPORT_PATH,
        agent_version=DEFAULT_OPENCODE_VERSION,
        agent_extra_kwargs=agent_extra_kwargs,
    )


def test_trial_config_passes_agent_extra_kwargs(tmp_path) -> None:
    config = _extra_kwargs_trial_config(tmp_path, {"arm": "cc"})
    assert config.agent.kwargs["arm"] == "cc"
    assert config.agent.kwargs["output_limit"] == 1024


def test_trial_config_rejects_extra_kwargs_clobbering_tito_fields(tmp_path) -> None:
    with pytest.raises(ValueError, match="may not override TITO fields"):
        _extra_kwargs_trial_config(tmp_path, {"output_limit": 1})


def test_reward_only_trial_config_omits_tito_artifact_downloads(tmp_path) -> None:
    config = harbor_adapter._build_trial_config(
        _fake_harbor(),
        template={
            "environment": {"type": "e2b"},
            "artifacts": [{"source": "/logs/verifier/reward.txt"}],
        },
        task_config={"path": "/tasks/example"},
        run_id="eval",
        trials_dir=tmp_path,
        harbor_environment="e2b",
        e2b_stage=SimpleNamespace(template="pinned", verifier_template=None),
        context_limit=4096,
        output_limit=1024,
        agent_import_path=OPENCODE_HARBOR_IMPORT_PATH,
        agent_version=DEFAULT_OPENCODE_VERSION,
    )

    assert config.artifacts == [{"source": "/logs/verifier/reward.txt"}]


def _write_collected_artifact(
    trial_path: Path, artifact: TITOTrajectoryArtifact, *, target: Path | None = None,
    launch_spec: str | None = None,
) -> None:
    spec = json.loads(launch_spec) if launch_spec else {}
    if spec:
        artifact = replace(artifact, trajectory_id=spec["trajectory_id"])
    target = target or trial_path / "artifacts" / "tito" / "compact"
    target.mkdir(parents=True, exist_ok=True)
    encoded = artifact.pack()
    (target / "trajectory.tito").write_bytes(encoded)
    (target / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "bundle_digest": spec.get("bundle_digest"),
                "trajectory_id": artifact.trajectory_id,
                "status": artifact.status,
                "terminal_reason": artifact.terminal_reason,
                "sha256": hashlib.sha256(encoded).hexdigest(),
                "bytes": len(encoded),
            }
        )
    )
    (target / "COMPLETE").write_text("complete\n")


def test_collected_artifact_is_checksum_and_schema_validated(tmp_path) -> None:
    artifact = _artifact()
    _write_collected_artifact(tmp_path, artifact)
    decoded, manifest = harbor_adapter._load_sidecar_artifact(tmp_path / "artifacts/tito/compact")
    assert decoded == artifact
    assert manifest["trajectory_id"] == artifact.trajectory_id


def test_parser_failure_evidence_survives_temporary_trial_cleanup(tmp_path, monkeypatch) -> None:
    import shutil
    from fireworks.training.sdk.tito import _failure_trace

    monkeypatch.setattr(
        _failure_trace,
        "_default_recorder",
        _failure_trace._FailureTraceRecorder(
            _failure_trace.TITOFailureTraceConfig(root_dir=tmp_path / "retained", min_free_bytes=0)
        ),
    )
    trial_path = tmp_path / "temporary-trial"
    artifact = replace(
        _artifact(),
        status="failed",
        terminal_reason="tito_sdk_parse_error",
        metadata={
            "tito_failure": {
                "code": "tito_sdk_parse_error",
                "trace_path": "/logs/tito/failures/writer/failed/evidence.jsonl",
            }
        },
    )
    _write_collected_artifact(trial_path, artifact)
    collected = trial_path / "artifacts/tito/failures/writer/failed/evidence.jsonl"
    collected.parent.mkdir(parents=True)
    collected.write_text(
        json.dumps({"event": "call_terminal", "arrays": {"completion_0_full_tokens": [1, 2, 3]}}) + "\n"
    )
    with pytest.raises(DiscardTrajectoryError) as failure:
        harbor_adapter._finish_harbor_trial(
            replace(_outcome(artifact=artifact), trial_path=trial_path),
            isolated_artifacts=trial_path / "artifacts/tito/compact",
            raw_rewards={"reward": 1},
            reward_key="reward",
            terminal_failure_reward=None,
            retry_names=frozenset(),
            retryable_e2b_timeout=False,
            retryable_sidecar_readiness=False,
        )
    shutil.rmtree(trial_path)
    retained = Path(failure.value.trace_path)
    assert retained.is_file()
    payload = json.loads(retained.read_text().splitlines()[-1])["payload"]
    assert json.loads(payload["collected_trace_jsonl"])["arrays"]["completion_0_full_tokens"] == [1, 2, 3]
    assert payload["artifact_base64"]


@pytest.mark.parametrize("incomplete_artifact", [False, True])
@pytest.mark.parametrize("retry_kind", [None, "e2b_timeout", "sidecar_readiness"])
@pytest.mark.parametrize("trace_state", ["failed", "pending"])
def test_detached_failure_trace_survives_missing_compact_artifact(
    tmp_path, monkeypatch, caplog, incomplete_artifact, retry_kind, trace_state
) -> None:
    import shutil
    from fireworks.training.sdk.tito import _failure_trace

    monkeypatch.setattr(
        _failure_trace, "_default_recorder",
        _failure_trace._FailureTraceRecorder(
            _failure_trace.TITOFailureTraceConfig(root_dir=tmp_path / "retained", min_free_bytes=0)
        ),
    )
    trial_path = tmp_path / "temporary-trial"
    if incomplete_artifact:
        _write_collected_artifact(trial_path, _artifact())
        (trial_path / "artifacts/tito/compact/COMPLETE").unlink()
    collected = trial_path / f"artifacts/tito/failures/writer/{trace_state}/evidence.jsonl"
    collected.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"event": "call_terminal", "arrays": {"completion_0_full_tokens": [1, 2, 3]}}) + "\n"
    collected.write_text(body)
    with pytest.raises(RecoverableRolloutError) as failure:
        harbor_adapter._finish_harbor_trial(
            replace(_outcome(), trial_path=trial_path),
            isolated_artifacts=trial_path / "artifacts/tito/compact",
            raw_rewards={"reward": 1}, reward_key="reward",
            terminal_failure_reward=None,
            retry_names=frozenset(), retryable_e2b_timeout=retry_kind == "e2b_timeout",
            retryable_sidecar_readiness=retry_kind == "sidecar_readiness",
        )
    import pickle

    error = pickle.loads(pickle.dumps(failure.value))
    shutil.rmtree(trial_path)
    assert len(error.trace_paths) == 1
    retained = Path(error.trace_paths[0])
    assert retained.read_text() == body
    assert str(retained) in caplog.text


def test_parser_failure_is_discarded_without_fresh_trajectory_retries() -> None:
    attempts = []

    async def operation(attempt):
        attempts.append(attempt)
        raise DiscardTrajectoryError("malformed output", "tito_sdk_parse_error", "/local/failure.jsonl")

    with pytest.raises(DiscardTrajectoryError) as failure:
        asyncio.run(tito_rollout.run_with_fresh_trajectory_retries(operation, task_name="test", retries=3))
    assert failure.value.trace_path == "/local/failure.jsonl"
    assert attempts == [0]


def test_user_config_error_escapes_without_retry_or_discard() -> None:
    from training.utils.errors import UserConfigError

    async def operation(attempt):
        assert attempt == 0
        raise UserConfigError("invalid Harbor setup")

    with pytest.raises(UserConfigError, match="invalid Harbor setup"):
        asyncio.run(tito_rollout.run_with_fresh_trajectory_retries(operation, task_name="test", retries=3))


def test_missing_or_corrupt_collected_artifact_is_retryable(tmp_path) -> None:
    with pytest.raises(RecoverableRolloutError, match="did not collect"):
        harbor_adapter._load_sidecar_artifact(tmp_path / "artifacts/tito/compact")
    _write_collected_artifact(tmp_path, _artifact())
    artifact_path = tmp_path / "artifacts" / "tito" / "compact" / "trajectory.tito"
    artifact_path.write_bytes(artifact_path.read_bytes() + b"corrupt")
    with pytest.raises(RecoverableRolloutError, match="byte count"):
        harbor_adapter._load_sidecar_artifact(tmp_path / "artifacts/tito/compact")


def test_harbor_trial_selects_configured_numeric_reward(monkeypatch, tmp_path) -> None:
    artifact = _artifact("partial-reward")

    class Trial:
        def __init__(self, config):
            self.config = config
            self._agent_timeout_sec = 7200

        @classmethod
        async def create(cls, config):
            return cls(config)

        async def run(self):
            trial_path = Path(self.config.trials_dir) / self.config.trial_name
            trial_path.mkdir(parents=True, exist_ok=True)
            _write_collected_artifact(trial_path, artifact, target=self.stage.artifacts, launch_spec=self.stage._launch_spec)
            return SimpleNamespace(
                task_name="example",
                trial_name=self.config.trial_name,
                verifier_result=SimpleNamespace(
                    rewards={"reward": 0.0, "partial": 0.75}
                ),
                exception_info=None,
            )

    harbor = _fake_harbor()
    harbor.Trial = Trial
    _mock_isolated_trial(monkeypatch, harbor)
    async def run_trial() -> harbor_adapter.HarborTrialOutcome:
        return await harbor_adapter.run_harbor_trial(
            task_config=_resolved_single_step_task(tmp_path),
            inference_key="inference-key",
            run_id="partial-reward-test",
            harbor_environment="docker",
            sidecar_bundle_path=tmp_path / "bundle.zip",
            sidecar_launch_spec=json.dumps(
                {
                    "bundle_digest": "fixture",
                    "inference_base_url": "https://api.fireworks.ai",
                }
            ),
            trials_dir=tmp_path / "trials",
            agent_import_path=OPENCODE_HARBOR_IMPORT_PATH,
            agent_version=DEFAULT_OPENCODE_VERSION,
            reward_key="partial",
        )

    outcome = asyncio.run(run_trial())
    repeated = asyncio.run(run_trial())
    assert outcome.trial_path != repeated.trial_path
    assert outcome.trial_path.is_dir()
    assert (outcome.trial_path / "artifacts/tito/compact/COMPLETE").is_file()
    assert repeated.trial_path.is_dir()
    assert outcome.reward_source == repeated.reward_source == "verifier"
    assert outcome.reward == 0.75
    assert outcome.environment_type == "docker"
    assert outcome.rewards == {"reward": 0.0, "partial": 0.75}


def test_harbor_retry_allowlist_is_typed_and_fails_unknown_names() -> None:
    names = harbor_adapter.validate_harbor_retry_exceptions(
        harbor_adapter.DEFAULT_HARBOR_RETRYABLE_EXCEPTIONS
    )
    assert "ApiRateLimitError" in names
    assert "AgentTimeoutError" not in names
    with pytest.raises(ValueError, match="missing required exception types"):
        harbor_adapter.validate_harbor_retry_exceptions({"ApiRateLimitError"})
    with pytest.raises(ValueError, match="unknown exception types: TypoError"):
        harbor_adapter.validate_harbor_retry_exceptions(
            {*harbor_adapter.DEFAULT_HARBOR_RETRYABLE_EXCEPTIONS, "TypoError"}
        )

    class ApiRateLimitError(Exception):
        pass

    with pytest.raises(RecoverableRolloutError, match="retryable error"):
        harbor_adapter._raise_trial_execution_failure(
            "during create",
            ApiRateLimitError("busy"),
            names,
        )

    class AgentTimeoutError(Exception):
        pass

    with pytest.raises(RuntimeError, match="non-retryable error") as failure:
        harbor_adapter._raise_trial_execution_failure(
            "during agent execution",
            AgentTimeoutError("provider-private-detail"),
            names,
        )
    assert "provider-private-detail" not in str(failure.value)
    assert failure.value.__suppress_context__


def test_e2b_stream_open_timeout_requires_exact_provider_traceback() -> None:
    marker = (
        "e2b.exceptions.TimeoutException: Request timed out: the stream didn't "
        "open within 'request_timeout' (60.0 seconds)."
    )
    exception = SimpleNamespace(
        exception_type="RuntimeError",
        exception_message="Agent install failed",
        exception_traceback=(
            'File "/site-packages/harbor/environments/e2b.py"\n'
            'File "/site-packages/e2b/envd/client_async.py"\n'
            f"{marker}"
        ),
    )
    assert e2b_failures._is_retryable_e2b_stream_open_timeout(
        exception, harbor_environment="e2b"
    )
    assert not e2b_failures._is_retryable_e2b_stream_open_timeout(
        exception, harbor_environment="docker"
    )
    assert not e2b_failures._is_retryable_e2b_stream_open_timeout(
        SimpleNamespace(
            exception_type="TimeoutException",
            exception_message=marker,
            exception_traceback="unrelated timeout",
        ),
        harbor_environment="e2b",
    )


def test_e2b_timeout_classifier_is_pinned_to_harbor_environment_module() -> None:
    e2b_environment = pytest.importorskip("harbor.environments.e2b")
    module_path = Path(e2b_environment.__file__).resolve().as_posix()
    assert module_path.endswith("/harbor/environments/e2b.py")


def test_e2b_isolated_compose_stream_timeout_is_retryable() -> None:
    marker = "Request timed out: the stream didn't open within 'request_timeout'"
    exception = SimpleNamespace(
        exception_type="NonZeroAgentExitCodeError",
        exception_message="agent exited",
        exception_traceback=(
            'File "/bundle/training/examples/harbor_rl/sandboxes/e2b/compose.py"\n'
            'File "/site-packages/e2b/envd/client_async.py"\n'
            f"e2b.exceptions.TimeoutException: {marker} (60.0 seconds)."
        ),
    )
    assert e2b_failures._is_retryable_e2b_stream_open_timeout(
        exception, harbor_environment="e2b"
    )


def test_e2b_sidecar_readiness_timeout_requires_exact_wrapped_traceback() -> None:
    marker = "TITO sidecar did not become ready within 600s"
    exception = SimpleNamespace(
        exception_type="RuntimeError",
        exception_message=f"Agent install failed: {marker}",
        exception_traceback=(
            'File "/bundle/training/examples/harbor_rl/sandboxes/e2b/tito.py"\n'
            f"TimeoutError: {marker}\n"
            "wrapper\n"
            f"RuntimeError: Agent install failed: {marker}"
        ),
    )
    assert e2b_failures._is_retryable_e2b_sidecar_readiness_timeout(
        exception, harbor_environment="e2b"
    )
    assert not e2b_failures._is_retryable_e2b_sidecar_readiness_timeout(
        exception, harbor_environment="docker"
    )
    assert not e2b_failures._is_retryable_e2b_sidecar_readiness_timeout(
        SimpleNamespace(
            exception_type="RuntimeError",
            exception_message=marker,
            exception_traceback=f"RuntimeError: Agent install failed: {marker}",
        ),
        harbor_environment="e2b",
    )

    inner_only_wrapper = SimpleNamespace(
        exception_type="RuntimeError",
        exception_message="Agent install failed",
        exception_traceback=(
            'File "/bundle/training/examples/harbor_rl/sandboxes/e2b/tito.py"\n'
            f"TimeoutError: {marker}"
        ),
    )
    assert e2b_failures._is_retryable_e2b_sidecar_readiness_timeout(
        inner_only_wrapper,
        harbor_environment="e2b",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("debug_enabled", [True, False])
async def test_e2b_retains_enabled_tito_debug_artifacts(tmp_path, debug_enabled) -> None:
    pytest.importorskip("e2b")
    pytest.importorskip("harbor")
    # lazy: this integration test needs the optional E2B and Harbor packages.
    from training.examples.harbor_rl.sandboxes.e2b.tito import E2BTitoStage

    fetched = []

    async def list_artifacts(*args):
        assert ("debug" in args) == debug_enabled
        return "debug\n" if debug_enabled else ""

    async def fetch_directory(source, destination, *, max_bytes):
        fetched.append((source, destination, max_bytes))

    stage = SimpleNamespace(
        _launched=True,
        _debug_enabled=debug_enabled,
        _host=list_artifacts,
        artifacts=tmp_path,
        ops=SimpleNamespace(_fetch_dir_from_host=fetch_directory),
    )
    await E2BTitoStage.retain_diagnostics(stage)
    if not debug_enabled:
        assert not fetched
        return
    assert len(fetched) == 1
    source, destination, max_bytes = fetched[0]
    assert source.endswith("/artifacts/debug")
    assert destination == tmp_path / "debug"
    assert max_bytes == 64 * 1024**2


def test_exposed_inference_key_is_redacted(tmp_path) -> None:
    (tmp_path / "trial.log").write_text("request used secret\n")
    existing_scratch = tmp_path / ".trial.log.redacting"
    existing_scratch.write_text("unrelated trial evidence")
    harbor_adapter._redact_trial_artifacts(tmp_path, "secret")
    assert existing_scratch.read_text() == "unrelated trial evidence"
    assert all(
        b"secret" not in path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    )


def test_opencode_timeout_plugin_hard_clamps_explicit_bash_timeouts() -> None:
    assert 'input.tool !== "bash"' in _TOOL_TIMEOUT_PLUGIN
    assert 'typeof output.args !== "object"' in _TOOL_TIMEOUT_PLUGIN
    assert 'hasOwnProperty.call(output.args, "timeout")' in _TOOL_TIMEOUT_PLUGIN
    assert "requested > maximum" in _TOOL_TIMEOUT_PLUGIN
    assert "output.args.timeout = maximum" in _TOOL_TIMEOUT_PLUGIN


def test_pi_extension_clamps_timeouts_and_rejects_session_branches() -> None:
    source = (
        Path(__file__).parents[2] / "examples/harbor_rl/harnesses/pi/extension.ts"
    ).read_text(encoding="utf-8")
    assert 'hasOwnProperty.call(input, "timeout")' in source
    assert "requested > toolTimeoutSeconds" in source
    assert "input.timeout = toolTimeoutSeconds" in source
    assert 'name: "textworld_action"' in source
    assert 'name: "textworld_reset"' in source
    assert 'pi.exec("textworld", [action]' in source
    assert 'pi.exec("textworld-reset", []' in source
    assert 'pi.setActiveTools(["textworld_action", "textworld_reset"])' in source
    assert "toolTimeoutSeconds * 1000" in source
    assert 'pi.on("session_before_tree"' in source
    assert 'pi.on("session_before_fork"' in source
    assert source.count("return { cancel: true }") >= 2


def test_pi_overflow_retry_marks_only_the_discarded_length_turn() -> None:
    stream = "\n".join(
        (
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "length",
                        "responseId": "chatcmpl-turn-1",
                    },
                }
            ),
            json.dumps(
                {
                    "type": "compaction_end",
                    "reason": "overflow",
                    "willRetry": True,
                    "aborted": False,
                }
            ),
        )
    )
    assert pi_rollout._pi_abandoned_turn_ids(stream) == {"turn-1"}


@pytest.mark.parametrize(
    ("prepare", "expected_marker", "expected_package"),
    [
        (
            lambda source, destination: prepare_opencode_tasks.prepare(
                source,
                destination,
                DEFAULT_OPENCODE_VERSION,
            ),
            "# Added by harbor_rl_opencode.prepare_opencode_tasks",
            f"opencode-ai@{DEFAULT_OPENCODE_VERSION}",
        ),
        (
            lambda source, destination: prepare_pi_tasks.prepare(
                source,
                destination,
            ),
            "# Added by fireworks TITO harbor.pi.prepare_tasks",
            "@earendil-works/pi-coding-agent@0.84.2",
        ),
        (
            lambda source, destination: prepare_mini_swe_tasks.prepare(
                source,
                destination,
            ),
            "# Added by fireworks TITO harbor.mini_swe.prepare_tasks",
            "mini-swe-agent==2.4.6",
        ),
        (
            lambda source, destination: prepare_mimoagent_tasks.prepare(
                source,
                destination,
            ),
            "# Added by fireworks TITO harbor.mimoagent.prepare_tasks",
            "XiaomiMiMo/mimoagent.git@467f0a19016f0ac4d63b8d17a1f0da9ba07f232c",
        ),
    ],
)
def test_prepared_harness_image_is_pinned_and_preserves_final_user(
    tmp_path, prepare, expected_marker, expected_package
) -> None:
    source = tmp_path / "source" / "task"
    environment = source / "environment"
    solution = source / "solution"
    environment.mkdir(parents=True)
    solution.mkdir()
    (source / "task.toml").write_text('[metadata]\nname = "task"\n')
    (environment / "Dockerfile").write_text("FROM debian:bookworm\nUSER task-user\n")
    (solution / "solve.sh").write_text("super-secret-solution\n")
    (solution / "solve.sh").chmod(0o600)
    prepared = prepare(source, tmp_path / "prepared")
    dockerfile = (prepared[0] / "environment" / "Dockerfile").read_text()
    assert expected_marker in dockerfile
    assert (
        f"LABEL ai.fireworks.tito.harness-marker={json.dumps(expected_marker)}"
        in dockerfile
    )
    assert expected_marker not in {
        line.strip() for line in dockerfile.splitlines()
    }
    assert expected_package in dockerfile
    assert "/opt/fireworks-tito" not in dockerfile
    assert "zstandard" not in dockerfile
    assert dockerfile.rstrip().endswith("USER task-user")
    assert not (prepared[0] / "solution" / "solve.sh").stat().st_mode & stat.S_IROTH


def test_prepare_pi_tasks_selects_requested_tasks_in_order(tmp_path) -> None:
    source = tmp_path / "source"
    for name in ("task-a", "task-b"):
        environment = source / name / "environment"
        environment.mkdir(parents=True)
        (source / name / "task.toml").write_text("", encoding="utf-8")
        (environment / "Dockerfile").write_text(
            "FROM debian:bookworm\n", encoding="utf-8"
        )

    prepared = prepare_pi_tasks.prepare(
        source,
        tmp_path / "prepared",
        task_names=("task-b", "task-a"),
    )

    assert [path.name for path in prepared] == ["task-b", "task-a"]


@pytest.mark.parametrize("base_image", ["mutable:latest", "image@sha256:bad"])
def test_prepared_task_rejects_mutable_base_image(tmp_path, base_image) -> None:
    source = tmp_path / "source" / "task"
    environment = source / "environment"
    environment.mkdir(parents=True)
    (source / "task.toml").write_text('[metadata]\nname = "task"\n')
    (environment / "Dockerfile").write_text("FROM base\n")
    with pytest.raises(ValueError, match="immutable image@sha256"):
        prepare_pi_tasks.prepare(
            source,
            tmp_path / "prepared",
            base_image=base_image,
        )


def _mock_isolated_trial(monkeypatch, harbor):
    create = harbor.Trial.create

    async def create_trial(config):
        trial = await create(config)

        def bind(stage):
            trial.stage = stage

        trial.agent = SimpleNamespace(_bind_policy_runtime=bind)
        trial.agent_environment = SimpleNamespace(bind_stage=lambda *_args, **_kwargs: None)
        add_hook = getattr(trial, "add_hook", None)
        trial.add_hook = lambda event, hook: add_hook(event, hook) if add_hook and event == "agent-end" else None
        return trial

    monkeypatch.setattr(harbor.Trial, "create", create_trial)
    monkeypatch.setattr(harbor_adapter, "_require_harbor", lambda: harbor)
    monkeypatch.setattr(harbor_adapter, "prepare_docker_tito_image", lambda: "sha256:fixture")


def _bound_probe_trial(run):
    """Minimal Harbor stand-in whose ``run`` behavior the test controls."""

    class Trial:
        def __init__(self, config):
            self.config = config
            self._agent_timeout_sec = 7200

        @classmethod
        async def create(cls, config):
            return cls(config)

        async def run(self):
            return await run(self)

    return Trial


def _bound_probe_kwargs(tmp_path):
    return dict(
        task_config=_resolved_single_step_task(tmp_path),
        inference_key="inference-key",
        run_id="bound-test",
        harbor_environment="docker",
        sidecar_bundle_path=tmp_path / "bundle.zip",
        sidecar_launch_spec=json.dumps(
            {"bundle_digest": "fixture", "inference_base_url": "https://api.fireworks.ai"}
        ),
        trials_dir=tmp_path / "trials",
        agent_import_path=OPENCODE_HARBOR_IMPORT_PATH,
        agent_version=DEFAULT_OPENCODE_VERSION,
    )


@pytest.mark.parametrize(
    ("setup_started", "agent_started", "pool_exhausted", "expected_reason"),
    [
        (True, False, True, "harbor_docker_network_pool_exhausted"),
        (True, True, True, "harbor_artifact_unavailable"),
        (False, False, True, "harbor_artifact_unavailable"),
        (True, False, False, "harbor_artifact_unavailable"),
    ],
)
def test_docker_network_pool_error_only_during_environment_startup(
    monkeypatch, tmp_path, setup_started, agent_started, pool_exhausted, expected_reason
) -> None:
    private_detail = "fixture-sensitive-detail"
    failure = (
        "all predefined address pools have been fully subnetted"
        if pool_exhausted
        else "unknown failure"
    )

    async def run(trial):
        return SimpleNamespace(
            task_name="example",
            trial_name=trial.config.trial_name,
            verifier_result=None,
            exception_info=SimpleNamespace(
                exception_type="RuntimeError", exception_message=f"{failure}: {private_detail}"
            ),
            environment_setup=SimpleNamespace(started_at=1 if setup_started else None),
            agent_execution=SimpleNamespace(started_at=1 if agent_started else None),
        )

    def materialize(_outcome):
        pytest.fail("A failed startup cannot yield a training sample")

    harbor = _fake_harbor()
    harbor.Trial = _bound_probe_trial(run)
    _mock_isolated_trial(monkeypatch, harbor)
    kwargs = _bound_probe_kwargs(tmp_path)
    with pytest.raises(DiscardTrajectoryError) as error:
        asyncio.run(harbor_adapter.run_harbor_trial(**kwargs, materializer=materialize))
    assert error.value.code == expected_reason
    assert private_detail not in str(error.value)
    assert private_detail not in repr(error.value.diagnostics)


@pytest.mark.parametrize(
    ("environment", "message"),
    [("daytona", "supports Docker and E2B"), ("e2b", "requires a prepared isolated template")],
)
def test_trial_rejects_unisolated_provider_before_creating_resources(
    tmp_path, monkeypatch, environment, message
) -> None:
    from training.utils.errors import UserConfigError

    def cannot_create():
        pytest.fail("Harbor loaded before isolation validation")

    monkeypatch.setattr(harbor_adapter, "_require_harbor", cannot_create)
    kwargs = _bound_probe_kwargs(tmp_path) | {"harbor_environment": environment}
    with pytest.raises(UserConfigError, match=message):
        asyncio.run(harbor_adapter.run_harbor_trial(**kwargs))


@pytest.mark.parametrize("failure_in_result", [True, False])
def test_e2b_vm_exit_retries_without_materializing(
    monkeypatch, tmp_path, failure_in_result
) -> None:
    e2b_exceptions = pytest.importorskip("e2b.exceptions")

    async def stopped(trial):
        if not failure_in_result:
            raise e2b_exceptions.SandboxNotRunningException("owned E2B sandbox stopped")
        return SimpleNamespace(
            task_name="fixture",
            trial_name=trial.config.trial_name,
            verifier_result=None,
            exception_info=SimpleNamespace(
                exception_type="SandboxNotRunningException",
                exception_message="owned E2B sandbox stopped",
            ),
        )

    harbor = _fake_harbor()
    harbor.Trial = _bound_probe_trial(stopped)
    _mock_isolated_trial(monkeypatch, harbor)
    kwargs = _bound_probe_kwargs(tmp_path) | {
        "harbor_environment": "e2b",
        "_e2b_template": SimpleNamespace(template_name="fixture", verifier_template=None, images={}),
        "materializer": lambda _outcome: pytest.fail("lost sandbox reached trainer"),
    }
    with pytest.raises(RecoverableRolloutError) as error:
        asyncio.run(harbor_adapter.run_harbor_trial(**kwargs))
    if failure_in_result:
        assert error.value.reason == "SandboxNotRunningException"
    else:
        assert "SandboxNotRunningException" in str(error.value)
        assert "owned E2B sandbox stopped" not in str(error.value)
        assert error.value.__suppress_context__


def test_whole_trial_bound_fires_and_is_counted(monkeypatch, tmp_path) -> None:
    from training.utils.rl import trial_events

    async def hang(_trial):
        await asyncio.sleep(30)

    harbor = _fake_harbor()
    harbor.Trial = _bound_probe_trial(hang)
    _mock_isolated_trial(monkeypatch, harbor)
    monkeypatch.setattr(harbor_adapter, "_trial_run_timeout_seconds", lambda _c: 0.2)
    trial_events.reset()
    with pytest.raises(RecoverableRolloutError, match="whole-trial bound") as raised:
        asyncio.run(harbor_adapter.run_harbor_trial(**_bound_probe_kwargs(tmp_path)))
    assert raised.value.reason == "whole_trial_bound"
    drained = trial_events.drain()
    assert drained["tito/trial/whole_trial_bound_firings"] == 1.0
    assert drained["tito/trial_failed/trial_wall_seconds_count"] == 1.0
    assert drained["tito/trial_failed/trial_wall_seconds_max"] >= 0.2
    assert not trial_events.drain()


def test_foreign_timeout_is_not_reported_as_the_trial_bound(
    monkeypatch, tmp_path
) -> None:
    """Harbor's unwrapped verifier-env timeout must classify, not masquerade."""

    from training.utils.rl import trial_events

    async def raise_timeout(_trial):
        raise asyncio.TimeoutError("verifier environment start timed out")

    harbor = _fake_harbor()
    harbor.Trial = _bound_probe_trial(raise_timeout)
    _mock_isolated_trial(monkeypatch, harbor)
    trial_events.reset()
    with pytest.raises(RuntimeError, match="non-retryable error: TimeoutError") as err:
        asyncio.run(harbor_adapter.run_harbor_trial(**_bound_probe_kwargs(tmp_path)))
    assert not isinstance(err.value, RecoverableRolloutError)
    assert not trial_events.drain()


def test_trial_bound_comes_from_the_trial_not_the_task_source() -> None:
    """A DeepSWE-shaped trial must bound above its own agent budget.

    The task source object carries no phase budgets, so reading them there
    returned the same default for every task -- below a DeepSWE agent budget,
    which made the bound fire on healthy trials.
    """
    trial = SimpleNamespace(
        _agent_timeout_sec=5400.0,
        _verifier_timeout_sec=1800.0,
        _agent_setup_timeout_sec=1800.0,
        _environment_build_timeout_sec=1800.0,
    )
    bound = harbor_adapter._trial_run_timeout_seconds(trial)
    # agent + verifier + setup + 2 builds + artifact slack
    assert bound == pytest.approx(5400.0 + 1800.0 + 1800.0 + 3600.0 + 900.0)
    assert bound > trial._agent_timeout_sec

    task_source = SimpleNamespace(name="deepswe", git_url="https://example/x")
    # The old source of truth yields no budgets at all, hence the guard below.
    assert harbor_adapter._trial_run_timeout_seconds(task_source) is None


def test_trial_bound_never_undercuts_the_agent_budget() -> None:
    trial = SimpleNamespace(
        _agent_timeout_sec=5400.0,
        _verifier_timeout_sec=0.0,
        _agent_setup_timeout_sec=0.0,
        _environment_build_timeout_sec=0.0,
    )
    assert harbor_adapter._trial_run_timeout_seconds(trial) == pytest.approx(
        5400.0 + 900.0
    )


def test_unbounded_agent_budget_leaves_the_trial_unbounded(
    monkeypatch, tmp_path
) -> None:
    """No declared agent budget means no derived bound, not an invented one."""
    artifact = _artifact("unbounded-agent")

    class Trial:
        def __init__(self, config):
            self.config = config
            self._agent_timeout_sec = None
            self.timeout_passed = "unset"

        @classmethod
        async def create(cls, config):
            return cls(config)

        async def run(self):
            trial_path = Path(self.config.trials_dir) / self.config.trial_name
            trial_path.mkdir(parents=True, exist_ok=True)
            _write_collected_artifact(trial_path, artifact, target=self.stage.artifacts, launch_spec=self.stage._launch_spec)
            return SimpleNamespace(
                task_name="example",
                trial_name=self.config.trial_name,
                verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
                exception_info=None,
            )

    assert harbor_adapter._trial_run_timeout_seconds(Trial(None)) is None

    harbor = _fake_harbor()
    harbor.Trial = Trial
    _mock_isolated_trial(monkeypatch, harbor)
    kwargs = _bound_probe_kwargs(tmp_path)
    outcome = asyncio.run(harbor_adapter.run_harbor_trial(**kwargs))
    assert outcome.reward == 1.0
    # No bound was derived, so no bound utilization is reported for it.
    assert "bound_utilization" not in outcome.phase_timings


def _resolved_single_step_task(tmp_path: Path) -> dict[str, str]:
    task = tmp_path / "task"
    task.mkdir(exist_ok=True)
    (task / "task.toml").write_text('[environment]\ndocker_image = "test:prepared"\n')
    return {"path": str(task)}


def test_temporary_receipt_failure_does_not_override_a_harbor_timeout(monkeypatch, tmp_path):
    pytest.importorskip("e2b")
    from tempfile import TemporaryDirectory

    class Trial:
        _agent_timeout_sec = 7200

        def __init__(self, config):
            self.config = config

        @classmethod
        async def create(cls, config):
            return cls(config)

        def add_hook(self, _event, collect):
            self.collect = collect

        async def run(self):
            await self.collect(None)
            return SimpleNamespace(
                task_name="example",
                trial_name=self.config.trial_name,
                verifier_result=None,
                exception_info=SimpleNamespace(
                    exception_type="AgentTimeoutError", exception_message="agent timed out",
                ),
            )

    def temporary_directory(*args, **kwargs):
        if kwargs.get("prefix") == "harbor-tito-receipt-":
            raise OSError("scratch unavailable")
        return TemporaryDirectory(*args, **kwargs)

    harbor = _fake_harbor()
    harbor.Trial = Trial
    _mock_isolated_trial(monkeypatch, harbor)
    monkeypatch.setattr(harbor_adapter.tempfile, "TemporaryDirectory", temporary_directory)
    kwargs = _bound_probe_kwargs(tmp_path) | {
        "harbor_environment": "e2b",
        "_e2b_template": SimpleNamespace(template_name="fixture", verifier_template=None, images={}),
        "sidecar_launch_spec": json.dumps(
            {"bundle_digest": "abc", "inference_base_url": "https://api.fireworks.ai"}
        ),
    }
    with pytest.raises(DiscardTrajectoryError) as error:
        asyncio.run(harbor_adapter.run_harbor_trial(**kwargs))
    assert error.value.diagnostics["final_error_kind"] == "AgentTimeoutError"
    assert error.value.__cause__.reason == "artifact_transfer"


def test_transfer_admission_releases_before_slow_verification(
    monkeypatch, tmp_path
):
    pytest.importorskip("e2b")
    async def run():
        count = 8
        active = peak = verifying = 0
        all_verifying = asyncio.Event()
        finish_verifier = asyncio.Event()

        class Trial:
            _agent_timeout_sec = 7200
            agent_environment = None

            def __init__(self, config):
                self.config = config

            @classmethod
            async def create(cls, config):
                return cls(config)

            def add_hook(self, _event, collect):
                self.collect = collect

            async def run(self):
                nonlocal verifying
                await self.collect(None)
                verifying += 1
                if verifying == count:
                    all_verifying.set()
                await finish_verifier.wait()
                return SimpleNamespace(
                    task_name="example", trial_name=self.config.trial_name,
                    verifier_result=SimpleNamespace(rewards={"reward": 1}),
                    exception_info=None,
                )

        async def collect(*_args, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(active, peak)
            try:
                await asyncio.sleep(0.01)
                kwargs["spool"].write_bytes(b"test")
                return kwargs["spool"], {}
            finally:
                active -= 1

        def finish(outcome, *, received_artifact, **_kwargs):
            assert received_artifact[0].read_bytes() == b"test"
            return outcome

        harbor = _fake_harbor()
        harbor.Trial = Trial
        _mock_isolated_trial(monkeypatch, harbor)
        monkeypatch.setattr(harbor_adapter, "collect_trajectory", collect)
        monkeypatch.setattr(harbor_adapter, "_finish_harbor_trial", finish)
        kwargs = _bound_probe_kwargs(tmp_path) | {
            "harbor_environment": "e2b",
            "_e2b_template": SimpleNamespace(template_name="fixture", verifier_template=None, images={}),
            "sidecar_launch_spec": json.dumps(
                {"bundle_digest": "abc", "inference_base_url": "https://api.fireworks.ai"}
            ),
        }
        results = asyncio.gather(*(
            harbor_adapter.run_harbor_trial(**(kwargs | {"run_id": f"receipt-{index}"}))
            for index in range(count)
        ))
        try:
            await asyncio.wait_for(all_verifying.wait(), timeout=5)
            assert peak == 4
        finally:
            finish_verifier.set()
            await results

    asyncio.run(run())



@pytest.mark.parametrize(
    ("exception_type", "readiness", "expected_reason"),
    [
        ("VerifierTimeoutError", False, "VerifierTimeoutError"),
        ("RemoteProtocolError", False, "RemoteProtocolError"),
        ("RuntimeError", True, "harbor_sidecar_readiness"),
    ],
)
@pytest.mark.parametrize("with_artifact", [False, True])
def test_infrastructure_failure_preempts_numeric_verifier_reward(
    tmp_path, exception_type, readiness, expected_reason, with_artifact
) -> None:
    outcome = replace(_outcome(), trial_path=tmp_path, exception_type=exception_type)
    if with_artifact:
        _write_collected_artifact(tmp_path, _artifact())
    with pytest.raises(RecoverableRolloutError) as error:
        harbor_adapter._finish_harbor_trial(
            outcome,
            isolated_artifacts=tmp_path / "artifacts/tito/compact",
            raw_rewards={"reward": 0.0},
            reward_key="reward",
            terminal_failure_reward=0.0,
            retry_names=harbor_adapter.DEFAULT_HARBOR_RETRYABLE_EXCEPTIONS,
            retryable_e2b_timeout=False,
            retryable_sidecar_readiness=readiness,
            require_trajectory_artifact=with_artifact,
        )
    assert error.value.reason == expected_reason


@pytest.mark.parametrize(
    ("exception_type", "terminal_reason", "raw_rewards", "expected_reward", "expected_source"),
    [
        ("NonZeroAgentExitCodeError", None, {"reward": 0.0}, 0.0, "verifier"),
        ("AgentTimeoutError", None, {"reward": -1.0}, -1.0, "verifier"),
        ("AgentTimeoutError", None, None, 0.0, "terminal_fallback"),
        (None, "context_budget_exhausted", None, 0.0, "terminal_fallback"),
    ],
)
def test_harbor_distinguishes_verifier_and_configured_limit_rewards(
    tmp_path, exception_type, terminal_reason, raw_rewards, expected_reward, expected_source
) -> None:
    outcome = replace(_outcome(), trial_path=tmp_path, exception_type=exception_type)
    artifact = _terminal_artifact(status="failed", reason=terminal_reason) if terminal_reason else _artifact()
    _write_collected_artifact(tmp_path, artifact)
    finished = harbor_adapter._finish_harbor_trial(
        outcome,
        isolated_artifacts=tmp_path / "artifacts/tito/compact",
        raw_rewards=raw_rewards,
        reward_key="reward",
        terminal_failure_reward=0.0,
        retry_names=frozenset(),
        retryable_e2b_timeout=False,
        retryable_sidecar_readiness=False,
    )
    assert finished.reward == expected_reward
    assert finished.reward_source == expected_source
    assert finished.exception_type == exception_type


@pytest.mark.parametrize("raw_rewards", [{}, {"partial": 1.0}])
def test_terminal_fallback_does_not_hide_a_missing_verifier_key(tmp_path, raw_rewards) -> None:
    outcome = replace(_outcome(), trial_path=tmp_path, exception_type="AgentTimeoutError")
    _write_collected_artifact(tmp_path, _artifact())
    with pytest.raises(RecoverableRolloutError) as failure:
        harbor_adapter._finish_harbor_trial(
            outcome,
            isolated_artifacts=tmp_path / "artifacts/tito/compact",
            raw_rewards=raw_rewards,
            reward_key="reward",
            terminal_failure_reward=0.0,
            retry_names=frozenset(),
            retryable_e2b_timeout=False,
            retryable_sidecar_readiness=False,
        )
    assert failure.value.reason == "harbor_missing_verifier_reward"


def test_generic_agent_failure_without_verdict_preserves_diagnostics(tmp_path, monkeypatch) -> None:
    from fireworks.training.sdk.tito import _failure_trace

    monkeypatch.setattr(
        _failure_trace,
        "_default_recorder",
        _failure_trace._FailureTraceRecorder(
            _failure_trace.TITOFailureTraceConfig(root_dir=tmp_path / "retained", min_free_bytes=0)
        ),
    )
    trial_path = tmp_path / "trial"
    outcome = replace(_outcome(), trial_path=trial_path, exception_type="NonZeroAgentExitCodeError")
    _write_collected_artifact(trial_path, _artifact())
    with pytest.raises(DiscardTrajectoryError) as error:
        harbor_adapter._finish_harbor_trial(
            outcome,
            isolated_artifacts=trial_path / "artifacts/tito/compact",
            raw_rewards=None,
            reward_key="reward",
            terminal_failure_reward=0.0,
            retry_names=frozenset(),
            retryable_e2b_timeout=False,
            retryable_sidecar_readiness=False,
        )
    assert error.value.code == "harbor_agent_error_without_reward"
    assert error.value.trace_path is not None
    assert Path(error.value.trace_path).is_file()


def test_malformed_sidecar_byte_count_is_retryable(tmp_path) -> None:
    _write_collected_artifact(tmp_path, _artifact())
    compact = tmp_path / "artifacts" / "tito" / "compact"
    manifest_path = compact / Path(harbor_adapter.SIDECAR_ARTIFACT_MANIFEST_PATH).name
    manifest = json.loads(manifest_path.read_text())
    manifest["bytes"] = {"invalid": True}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(RecoverableRolloutError, match="byte count"):
        harbor_adapter._load_sidecar_artifact(tmp_path / "artifacts/tito/compact")


def test_verifier_failure_hidden_by_agent_timeout_retries(monkeypatch, tmp_path) -> None:
    from datetime import datetime, timezone

    async def run(trial):
        path = Path(trial.config.trials_dir) / trial.config.trial_name
        _write_collected_artifact(path, _artifact(), target=trial.stage.artifacts, launch_spec=trial.stage._launch_spec)
        stamp = datetime.now(timezone.utc)
        return SimpleNamespace(
            task_name="example",
            trial_name=trial.config.trial_name,
            verifier_result=None,
            verifier=SimpleNamespace(started_at=stamp, finished_at=stamp),
            exception_info=SimpleNamespace(
                exception_type="AgentTimeoutError", exception_message="agent timed out"
            ),
        )

    harbor = _fake_harbor()
    harbor.Trial = _bound_probe_trial(run)
    _mock_isolated_trial(monkeypatch, harbor)
    with pytest.raises(RecoverableRolloutError) as failure:
        asyncio.run(
            harbor_adapter.run_harbor_trial(
                **_bound_probe_kwargs(tmp_path), terminal_failure_reward=0.0
            )
        )
    assert failure.value.reason == "harbor_verifier_missing_result"
    assert failure.value.diagnostics["final_error_kind"] == "AgentTimeoutError"


@pytest.mark.parametrize(
    ("address", "port", "expected"),
    [
        (None, None, None),
        ("192.0.2.2", "18790", ("192.0.2.2", 18790)),
        ("192.0.2.2", None, None),
        ("0.0.0.0", "18790", None),
        ("192.0.2.2", "65536", None),
    ],
)
def test_isolated_sidecar_listener_settings(monkeypatch, address, port, expected):
    for name, value in (
        (sidecar_runtime.SIDECAR_BIND_ADDRESS_ENV, address),
        (sidecar_runtime.SIDECAR_PORT_ENV, port),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    if expected is None:
        with pytest.raises(ValueError, match="sidecar listener requires"):
            sidecar_runtime._sidecar_listener()
    else:
        assert sidecar_runtime._sidecar_listener() == expected
    assert not Path(sidecar_runtime.SIDECAR_CONTEXT_OVERFLOW_PATH).is_relative_to(sidecar_runtime.SIDECAR_ROOT)


def test_prepare_offline_verifier_cache_off_on_and_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training.examples.harbor_rl.tito import prepare_tasks as tito_prepare_mod
    from training.examples.harbor_rl.tito.prepare_tasks import (
        OFFLINE_VERIFIER_CACHE_MARKER,
        append_offline_verifier_cache_layer,
    )

    source = tmp_path / "source" / "task"
    environment = source / "environment"
    environment.mkdir(parents=True)
    (source / "task.toml").write_text('[metadata]\nname = "task"\n', encoding="utf-8")
    (environment / "Dockerfile").write_text(
        "FROM debian:bookworm\nUSER task-user\n",
        encoding="utf-8",
    )

    # 1. Option off (default): Dockerfile has no offline-verifier precompile layer or UV_OFFLINE env.
    prepared_off = prepare_mini_swe_tasks.prepare(source, tmp_path / "prepared_off")
    df_off = (prepared_off[0] / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert OFFLINE_VERIFIER_CACHE_MARKER not in df_off
    assert "swebench==4.0.3" not in df_off
    assert "UV_OFFLINE=1" not in df_off
    assert df_off.rstrip().endswith("USER task-user")

    # 2. Option on: order is base -> harness install -> verifier prewarm (with uv bootstrap fallback) -> offline ENV last.
    prepared_on = prepare_mini_swe_tasks.prepare(
        source,
        tmp_path / "prepared_on",
        offline_verifier_cache=True,
    )
    df_on_path = prepared_on[0] / "environment" / "Dockerfile"
    df_on = df_on_path.read_text(encoding="utf-8")
    assert df_on.count(OFFLINE_VERIFIER_CACHE_MARKER) == 1
    assert "swebench==4.0.3" in df_on
    assert "PIP_NO_BUILD_ISOLATION=0" in df_on
    assert "PIP_NO_BUILD_ISOLATION=1" not in df_on
    assert "command -v uv" in df_on and "uv==0.12.17" in df_on
    assert df_on.rstrip().endswith("USER task-user")

    idx_from = df_on.index("FROM debian:bookworm")
    idx_harness = df_on.index("mini-swe-agent==")
    idx_prewarm = df_on.index("uv run /tmp/_warm_swebench_verifier.py")
    idx_offline_env = df_on.index("UV_OFFLINE=1")
    assert idx_from < idx_harness < idx_prewarm < idx_offline_env

    # Empirical check: PIP_NO_BUILD_ISOLATION=0 + PIP_NO_INDEX=1 lets pip prepare editable pyproject.toml offline.
    venv_dir = tmp_path / "pip_isolation_venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    pip_py = venv_dir / "bin" / "python"
    has_pip = subprocess.run([str(pip_py), "-c", "import pip, setuptools"], check=False).returncode == 0
    if not has_pip and Path("/usr/share/python-wheels").is_dir():
        subprocess.run(
            [str(pip_py), "-m", "ensurepip", "--upgrade"],
            check=False,
            capture_output=True,
        )
        subprocess.run(
            [str(pip_py), "-m", "pip", "install", "--no-index", "--find-links=/usr/share/python-wheels", "setuptools"],
            check=False,
            capture_output=True,
        )
        has_pip = subprocess.run([str(pip_py), "-c", "import pip, setuptools"], check=False).returncode == 0
    if has_pip:
        dummy_proj = tmp_path / "dummy_editable"
        (dummy_proj / "dummy_editable").mkdir(parents=True)
        (dummy_proj / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["setuptools>=40"]\nbuild-backend = "setuptools.build_meta"\n'
            '[project]\nname = "dummy-editable"\nversion = "0.1.0"\n',
            encoding="utf-8",
        )
        (dummy_proj / "dummy_editable" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
        offline_env = {
            **dict(__import__("os").environ),
            "UV_OFFLINE": "1",
            "PIP_NO_BUILD_ISOLATION": "0",
            "PIP_NO_INDEX": "1",
        }
        res_ok = subprocess.run(
            [str(pip_py), "-m", "pip", "install", "--no-deps", "--dry-run", "-e", str(dummy_proj)],
            env=offline_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_ok.returncode == 0, res_ok.stderr

    # 3. Direct helper is idempotent; preparing an already-prewarmed task keeps base -> harness -> prewarm -> offline ENV last.
    append_offline_verifier_cache_layer(df_on_path)
    assert df_on_path.read_text(encoding="utf-8") == df_on

    prelayered = tmp_path / "prelayered" / "task"
    (prelayered / "environment").mkdir(parents=True)
    (prelayered / "task.toml").write_text('[metadata]\nname = "task"\n', encoding="utf-8")
    df_prelayered = prelayered / "environment" / "Dockerfile"
    df_prelayered.write_text("FROM debian:bookworm\nUSER task-user\n", encoding="utf-8")
    append_offline_verifier_cache_layer(df_prelayered)

    prepared_twice = prepare_mini_swe_tasks.prepare(
        prelayered,
        tmp_path / "prepared_twice",
        offline_verifier_cache=True,
    )
    df_twice = (prepared_twice[0] / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert df_twice.count(OFFLINE_VERIFIER_CACHE_MARKER) == 1
    assert df_twice.count("UV_OFFLINE=1") == 1
    assert (
        df_twice.index("FROM debian:bookworm")
        < df_twice.index("mini-swe-agent==")
        < df_twice.index("uv run /tmp/_warm_swebench_verifier.py")
        < df_twice.index("UV_OFFLINE=1")
    )
    assert df_twice.rstrip().endswith("USER task-user")

    # 4. --base-image override without preinstalled uv installs pinned uv before running uv prewarm.
    monkeypatch.setattr(tito_prepare_mod, "_base_image_user", lambda _img: "base-user")
    digest_base = "debian@sha256:" + "a" * 64
    prepared_base = prepare_mini_swe_tasks.prepare(
        source,
        tmp_path / "prepared_base_override",
        base_image=digest_base,
        offline_verifier_cache=True,
    )
    df_base = (prepared_base[0] / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert df_base.startswith(f"FROM {digest_base}\n")
    assert (
        df_base.index("mini-swe-agent==")
        < df_base.index("uv==0.12.17")
        < df_base.index("uv run /tmp/_warm_swebench_verifier.py")
        < df_base.index("UV_OFFLINE=1")
    )
    assert df_base.rstrip().endswith("USER base-user")

    # 5. Bootstrap uv lives in a private venv and only /opt/fireworks-uv/bin-only (containing solely uv) is on PATH,
    #    so the task image's python/python3/pip are never shadowed.
    env_lines = [ln.strip() for ln in df_base.splitlines() if ln.strip().startswith("ENV ") and "UV_OFFLINE=1" in ln]
    assert len(env_lines) == 1
    env_line = env_lines[0]
    assert '/opt/fireworks-uv/bin-only:${PATH}' in env_line
    assert '/opt/fireworks-uv/venv/bin' not in env_line
    assert '/opt/fireworks-uv/bin:' not in env_line
    assert 'ln -sf /opt/fireworks-uv/venv/bin/uv /opt/fireworks-uv/bin-only/uv' in df_base

    # Empirically verify the PATH/symlink layout exposes uv without changing resolved python/python3/pip.
    sim_root = tmp_path / "uv_isolation_sim"
    venv_bin = sim_root / "opt_fw_uv" / "venv" / "bin"
    bin_only = sim_root / "opt_fw_uv" / "bin-only"
    task_bin = sim_root / "task_python_bin"
    venv_bin.mkdir(parents=True)
    bin_only.mkdir(parents=True)
    task_bin.mkdir(parents=True)
    for tool in ("python", "python3", "pip", "uv"):
        p = venv_bin / tool
        p.write_text("#!/bin/sh\necho venv\n", encoding="utf-8")
        p.chmod(0o755)
    for tool in ("python", "python3", "pip"):
        p = task_bin / tool
        p.write_text("#!/bin/sh\necho task\n", encoding="utf-8")
        p.chmod(0o755)
    (bin_only / "uv").symlink_to(venv_bin / "uv")

    sim_path = env_line.split('PATH="', 1)[1].split('"', 1)[0]
    sim_path = sim_path.replace("/opt/fireworks-uv", str(sim_root / "opt_fw_uv")).replace(
        "${PATH}", f"{task_bin}:/usr/bin:/bin"
    )
    resolved_bins = subprocess.check_output(
        ["/bin/sh", "-c", "command -v uv && command -v python && command -v python3 && command -v pip"],
        env={"PATH": sim_path},
        text=True,
    ).splitlines()
    assert resolved_bins == [
        str(bin_only / "uv"),
        str(task_bin / "python"),
        str(task_bin / "python3"),
        str(task_bin / "pip"),
    ]




@pytest.mark.parametrize("reward_only", [False, True])
def test_fixed_eval_uses_the_same_rollout_with_optional_reward_only(reward_only):
    from training.examples.harbor_rl.tito.evaluate import make_fixed_evaluation
    from training.utils.rl.heldout import evaluation_rollout_fn

    calls = []

    async def rollout(row, *, evaluation=False, reward_only=False):
        calls.append((row["task_name"], evaluation, reward_only))
        return None

    options = {"reward_only": True} if reward_only else {}
    evaluate = make_fixed_evaluation([{"task_name": "a"}], completions_per_prompt=1, **options)
    metrics = asyncio.run(evaluate(2, evaluation_rollout_fn(rollout)))
    assert calls == [("a", True, reward_only)]
    assert metrics["eval/no_trajectory"] == 1


def test_harbor_defaults_to_certified_qwen_tokenizer_revision():
    from training.examples.harbor_rl.tito import resolve_tokenizer_revision

    assert resolve_tokenizer_revision("zai-org/GLM-5.4") == "e123c583d8cea643b7fec941d9b4b925a4ca4c2b"
    assert resolve_tokenizer_revision("zai-org/GLM-5.4", "override") == "override"
    assert resolve_tokenizer_revision("Qwen/Qwen3.8-27B") == "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    assert resolve_tokenizer_revision("Qwen/Qwen3.8-27B", "override") == "override"
    assert resolve_tokenizer_revision("another-model") is None


def test_harbor_harness_registry_covers_rollout_modules() -> None:
    from training.examples.harbor_rl import harnesses

    harness_dir = Path(harnesses.__file__).parent
    assert set(harnesses.HARNESSES) == {
        path.parent.name for path in harness_dir.glob("*/rollout.py")
    }
