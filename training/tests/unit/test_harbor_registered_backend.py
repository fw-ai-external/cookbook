"""The registered E2B hook stays outside the isolated-v2 template path."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.examples.harbor_rl.tito import trial
from training.examples.harbor_rl.tito.rollout import HarborSettings
from training.examples.harbor_rl.tito.sidecar import TITOSidecarSettings


class _Backend:
    def __init__(self) -> None:
        self.configured = False
        self.validated = False

    async def prepare_task(self, row, task_config):
        return (row, task_config)

    def create_stage(self, **kwargs):
        raise _StageReached

    def configure_environment(self, environment, *, stage, task_config, plan):
        self.configured = True
        assert plan == "registered-task"
        environment.update(
            import_path="tests:RegisteredEnvironment",
            kwargs={"registered": True},
            force_build=False,
        )

    def configure_trial(self, config, *, plan):
        self.validated = True
        assert plan == "registered-task"
        return config


class _StageReached(Exception):
    pass


def test_registered_backend_config_bypasses_native_template_fields(tmp_path):
    backend = _Backend()
    harbor = SimpleNamespace(
        TrialConfig=SimpleNamespace(model_validate=lambda document: document)
    )
    config = trial._build_trial_config(
        harbor,
        template={"environment": {"kwargs": {"existing": 1}}},
        task_config={"path": str(tmp_path)},
        run_id="registered-task",
        trials_dir=tmp_path,
        harbor_environment="e2b",
        agent_import_path="tests:Agent",
        agent_version="1",
        e2b_stage=object(),
        backend=backend,
        backend_plan="registered-task",
    )
    assert backend.configured and backend.validated
    assert config["environment"]["import_path"] == "tests:RegisteredEnvironment"
    assert config["environment"]["force_build"] is False
    assert config["environment"]["kwargs"] == {"registered": True}


def test_registered_backend_reaches_stage_without_pin_or_docker_validation(
    tmp_path, monkeypatch
):
    backend = _Backend()
    monkeypatch.setattr(trial, "_require_harbor", lambda: object())
    monkeypatch.setattr(
        "training.examples.harbor_rl.tito._ingress.require_harbor_request_policy",
        lambda: None,
    )
    monkeypatch.setattr(
        trial,
        "validate_docker_tito_task",
        lambda *args, **kwargs: pytest.fail("built-in task validator was called"),
    )
    task = tmp_path / "compose-task"
    task.mkdir()
    with pytest.raises(_StageReached):
        asyncio.run(trial.run_harbor_trial(
            task_config={"path": str(task)},
            inference_key="offline-fixture",
            run_id="registered-task",
            harbor_environment="e2b",
            sidecar_bundle_path=tmp_path / "bundle.zip",
            sidecar_launch_spec=json.dumps({"bundle_digest": "offline-fixture"}),
            agent_import_path="tests:Agent",
            agent_version="1",
            _backend=backend,
            _backend_plan="registered-task",
        ))


def test_registered_backend_rejects_conflicting_manifest():
    backend = _Backend()
    tito = TITOSidecarSettings(renderer_name="offline", bundle_root=Path("bundles"))
    with pytest.raises(ValueError, match="cannot use an isolated-v2 manifest"):
        HarborSettings(
            tito=tito,
            environment="e2b",
            e2b_template_manifest="pins.json",
            backend=backend,
        )
