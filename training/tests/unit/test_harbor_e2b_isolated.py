"""Regressions for the controller-owned E2B launch and task routing."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("e2b")
pytest.importorskip("harbor")

from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from training.examples.harbor_rl.sandboxes.e2b import isolated
from training.examples.harbor_rl.sandboxes.e2b.tito import E2BTitoStage


def environment(tmp_path, *, verifier=False):
    constructor_args = {
        "environment_dir": tmp_path / ("tests" if verifier else "environment"),
        "environment_name": "example",
        "session_id": "test",
        "trial_paths": TrialPaths(trial_dir=tmp_path / "trial"),
        "task_env_config": EnvironmentConfig(docker_image="fixture:offline"),
        "agent_template": "agent-fixture",
        "verifier_template": "verifier-fixture",
        "verifier_timeout_seconds": 75,
    }
    return isolated.IsolatedTitoE2BEnvironment(**constructor_args)


@pytest.mark.asyncio
async def test_agent_operations_are_unavailable_before_binding(tmp_path):
    env = environment(tmp_path)
    with pytest.raises(RuntimeError, match="was not bound"):
        await env.start(force_build=False)
    for method, args in (
        ("exec", ("true",)),
        ("upload_file", ("local", "/remote")),
        ("upload_dir", ("local", "/remote")),
        ("download_file", ("/remote", "local")),
        ("download_dir", ("/remote", "local")),
        ("is_dir", ("/remote",)),
        ("is_file", ("/remote",)),
        ("stop_service", ("main",)),
    ):
        with pytest.raises(RuntimeError, match="stage is unavailable"):
            await getattr(env, method)(*args)

    # These methods are pure, use the checked Exec/file methods, or raise
    # NotImplementedError (attach) in pinned Harbor.
    inherited = {
        "context_id",
        "download_dir_filtered",
        "download_dir_with_exclusions",
        "empty_dirs",
        "ensure_dirs",
        "is_main_service",
        "network_policy",
        "os",
        "preflight",
        "prepare_logs_for_host",
        "reset_dirs",
        "resource_capabilities",
        "run_healthcheck",
        "scoped_exec_env",
        "scoped_output_callback",
        "service_download_dir_with_exclusions",
        "service_is_dir",
        "set_network_policy",
        "task_os",
        "type",
        "validate_network_policy_support",
        "with_default_user",
        "attach",
    }
    public = {
        name
        for cls in type(env).__mro__[1:-1]
        for name in vars(cls)
        if not name.startswith("_")
    }
    assert public - inherited <= vars(type(env)).keys()


@pytest.mark.asyncio
async def test_bound_agent_routes_commands_to_task_without_native_vm_exec(tmp_path):
    env = environment(tmp_path)
    ops = SimpleNamespace(exec=AsyncMock())
    stage = SimpleNamespace(template="agent-fixture", ops=ops)
    env.bind_stage(stage, timeout_seconds=60)
    await env.service_exec(
        "echo hello", service="peer", cwd="/workspace", user=123, env={"TEST": "value"}
    )
    ops.exec.assert_awaited_once_with(
        "echo hello",
        service="peer",
        cwd="/workspace",
        user=123,
        env={"TEST": "value"},
        timeout_sec=None,
    )


@pytest.mark.asyncio
async def test_pristine_verifier_starts_with_deny_all_and_ignores_agent_pin(
    tmp_path, monkeypatch
):
    create = AsyncMock(return_value=SimpleNamespace(kill=AsyncMock()))
    monkeypatch.setattr(isolated, "create_isolated_sandbox", create)
    env = environment(tmp_path, verifier=True)
    monkeypatch.setattr(env, "ensure_dirs", AsyncMock())
    monkeypatch.setattr(env, "_upload_environment_dir_after_start", AsyncMock())
    await env.start(force_build=False)
    create.assert_awaited_once_with(
        "verifier-fixture", timeout=75, sampler_hostname=None
    )
    await env.stop(delete=True)
    create.return_value.kill.assert_awaited_once()


def stage(tmp_path):
    return E2BTitoStage(
        bundle=Path(tmp_path / "bundle.zip"),
        template="agent-fixture",
        images={},
        task_services={},
        sampler_hostname="inference.example.com",
    )


@pytest.mark.asyncio
async def test_stage_cannot_publish_launch_spec_without_live_attestation(
    tmp_path, monkeypatch
):
    runtime = stage(tmp_path)
    runtime.bind_launch_spec('{"trajectory_id": "fixture"}')
    write = AsyncMock()
    monkeypatch.setattr(runtime, "_write", write)
    with pytest.raises(RuntimeError, match="must be attested"):
        await runtime.open(None)
    write.assert_not_awaited()


@pytest.mark.asyncio
async def test_terminal_intent_is_single_write_and_uses_controller_owned_file(
    tmp_path, monkeypatch
):
    runtime = stage(tmp_path)
    write = AsyncMock()
    monkeypatch.setattr(runtime, "_write", write)
    await runtime._publish_terminal("completed", None)
    await runtime._publish_terminal("abandoned", "cancel")
    write.assert_awaited_once()
    assert (
        write.call_args.args[0].as_posix() == "/run/harbor-tito/control/terminal.json"
    )
    assert write.call_args.kwargs == {"once": True}


@pytest.mark.asyncio
async def test_e2b_verifies_receipt_paths_before_creating_root_reader(tmp_path):
    from training.utils.rl.async_rl.errors import RecoverableRolloutError

    runtime = stage(tmp_path)
    host = AsyncMock(return_value=SimpleNamespace(return_code=1))
    runtime._ops = SimpleNamespace(_host_exec=host)
    with pytest.raises(RecoverableRolloutError) as failure:
        await runtime.artifact_reader(None, 30)
    assert failure.value.reason == "artifact_integrity"
    host.assert_awaited_once()
    command = host.call_args.args[0]
    assert "test -f" in command and "test -L" in command
    assert all(
        name in command for name in ("trajectory.tito", "trajectory.json", "COMPLETE")
    )
