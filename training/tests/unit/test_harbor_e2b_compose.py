"""Verify task commands and file transfers stay inside the selected service."""

from __future__ import annotations

import inspect
import shlex
from types import SimpleNamespace

import pytest

pytest.importorskip("e2b")
pytest.importorskip("harbor")

from harbor.environments.dind_compose import DinDComposeOps

from training.examples.harbor_rl.sandboxes.e2b.compose import E2BComposeOps


@pytest.mark.asyncio
async def test_e2b_compose_routes_main_and_declared_peer_commands() -> None:
    commands = []

    async def run(command, *, user, timeout):
        commands.append((shlex.split(command), user, timeout))
        return SimpleNamespace(stdout="fixture", stderr="", exit_code=0)

    env = SimpleNamespace(_sandbox=SimpleNamespace(commands=SimpleNamespace(run=run)))
    ops = E2BComposeOps(
        env,
        project="fixture",
        compose_path="/tmp/owned/compose.json",
        services={"peer"},
    )
    await ops.exec("printf fixture", timeout_sec=4)
    await ops.service_exec("printf peer", service="peer", user="app", timeout_sec=5)

    prefix = [
        "docker",
        "compose",
        "--env-file",
        "/dev/null",
        "--project-name",
        "fixture",
        "--file",
        "/tmp/owned/compose.json",
        "exec",
        "-T",
    ]
    assert commands == [
        ([*prefix, "main", "bash", "-lc", "printf fixture"], "root", 4),
        ([*prefix, "-u", "app", "peer", "sh", "-c", "printf peer"], "root", 5),
    ]


@pytest.mark.asyncio
async def test_e2b_compose_rejects_unowned_service_operations(tmp_path) -> None:
    ops = E2BComposeOps(
        SimpleNamespace(_sandbox=None),
        project="fixture",
        compose_path="/tmp/owned/compose.json",
        services={"peer"},
    )
    operations = {
        "exec": ("true",),
        "service_exec": ("true",),
        "download_file": ("/fixture", tmp_path / "file"),
        "service_download_file": ("/fixture", tmp_path / "file"),
        "download_dir": ("/fixture", tmp_path / "dir"),
        "service_download_dir": ("/fixture", tmp_path / "dir"),
        "stop_service": (),
    }
    assert operations.keys() == {
        name
        for name, method in inspect.getmembers(
            DinDComposeOps, inspect.iscoroutinefunction
        )
        if not name.startswith("_")
        and "service" in inspect.signature(method).parameters
    }
    for name, args in operations.items():
        with pytest.raises(ValueError, match="only address"):
            await getattr(ops, name)(*args, service="tito")


@pytest.mark.asyncio
async def test_e2b_compose_leaves_destination_intact_after_download_failure(
    tmp_path,
) -> None:
    async def transfer():
        yield b"partial"
        raise OSError("disconnected")

    async def read(path, *, format, user, request_timeout):
        assert path == "/tmp/remote"
        assert format == "stream"
        assert user == "root"
        return transfer()

    env = SimpleNamespace(_sandbox=SimpleNamespace(files=SimpleNamespace(read=read)))
    ops = E2BComposeOps(
        env, project="fixture", compose_path="/tmp/owned/compose.json", services=set()
    )
    parent = tmp_path / "nested"
    parent.mkdir()
    target = parent / "output"
    target.write_bytes(b"existing")
    with pytest.raises(OSError, match="disconnected"):
        await ops._fetch_file_from_host("/tmp/remote", target)
    assert target.read_bytes() == b"existing"
    assert list(parent.iterdir()) == [target]
