"""Verify E2B policy before a controller can upload any trial data."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("e2b")

from training.examples.harbor_rl.sandboxes.e2b.network import (
    AsyncSandbox,
    create_isolated_sandbox,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hostname", [None, "inference.example.com", "Inference.Example.COM"]
)
async def test_isolated_create_reads_back_exact_policy(monkeypatch, hostname):
    expected = {
        "allow_out": [hostname.lower()] if hostname is not None else [],
        "deny_out": ["0.0.0.0/0"],
        "dns_servers": [],
        "allow_public_traffic": False,
    }
    sandbox = SimpleNamespace(
        get_info=AsyncMock(return_value=SimpleNamespace(network=expected.copy())),
        kill=AsyncMock(),
    )
    create = AsyncMock(return_value=sandbox)
    monkeypatch.setattr(AsyncSandbox, "create", create)
    assert (
        await create_isolated_sandbox("pin", timeout=60, sampler_hostname=hostname)
        is sandbox
    )
    create.assert_awaited_once_with(
        template="pin", secure=True, timeout=60, network=expected
    )
    sandbox.get_info.assert_awaited_once()
    sandbox.kill.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mismatch",
    [
        {"allow_out": ["other.example.com"]},
        {"deny_out": []},
        {"dns_servers": ["192.0.2.1"]},
        {"dns_servers": None},
        {"allow_public_traffic": True},
        {"rules": {"inference.example.com": [{}]}},
    ],
)
async def test_isolated_create_kills_sandbox_on_policy_mismatch(monkeypatch, mismatch):
    policy = {
        "allow_out": ["inference.example.com"],
        "deny_out": ["0.0.0.0/0"],
        "dns_servers": [],
        "allow_public_traffic": False,
        **mismatch,
    }
    sandbox = SimpleNamespace(
        get_info=AsyncMock(return_value=SimpleNamespace(network=policy)),
        kill=AsyncMock(),
    )
    monkeypatch.setattr(AsyncSandbox, "create", AsyncMock(return_value=sandbox))
    with pytest.raises(RuntimeError, match="did not apply"):
        await create_isolated_sandbox(
            "pin", timeout=60, sampler_hostname="inference.example.com"
        )
    sandbox.kill.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hostname",
    [
        "*.example.com",
        "192.0.2.1",
        "0.0.0.0/0",
        "-inference.example.com",
        "example-.com",
    ],
)
async def test_isolated_create_rejects_broad_egress_policies(monkeypatch, hostname):
    create = AsyncMock()
    monkeypatch.setattr(AsyncSandbox, "create", create)
    with pytest.raises(ValueError, match="exact sampler DNS"):
        await create_isolated_sandbox("pin", timeout=60, sampler_hostname=hostname)
    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_isolated_create_finishes_cleanup_after_repeated_cancellation(
    monkeypatch,
):
    read_started = asyncio.Event()
    kill_started = asyncio.Event()
    allow_kill = asyncio.Event()

    async def get_info():
        read_started.set()
        await asyncio.Event().wait()

    async def kill():
        kill_started.set()
        await allow_kill.wait()

    sandbox = SimpleNamespace(get_info=get_info, kill=AsyncMock(side_effect=kill))
    monkeypatch.setattr(AsyncSandbox, "create", AsyncMock(return_value=sandbox))
    attempt = asyncio.create_task(
        create_isolated_sandbox("pin", timeout=60, sampler_hostname=None)
    )
    await read_started.wait()
    attempt.cancel()
    await kill_started.wait()
    attempt.cancel()
    await asyncio.sleep(0)
    assert not attempt.done()
    allow_kill.set()
    with pytest.raises(asyncio.CancelledError):
        await attempt
    sandbox.kill.assert_awaited_once()


@pytest.mark.asyncio
async def test_isolated_create_releases_handle_returned_after_cancellation(monkeypatch):
    create_started = asyncio.Event()
    finish_create = asyncio.Event()

    sandbox = SimpleNamespace(get_info=AsyncMock(), kill=AsyncMock())

    async def create(**kwargs):
        create_started.set()
        await finish_create.wait()
        return sandbox

    monkeypatch.setattr(AsyncSandbox, "create", create)
    attempt = asyncio.create_task(
        create_isolated_sandbox("pin", timeout=60, sampler_hostname=None)
    )
    await create_started.wait()
    attempt.cancel()
    await asyncio.sleep(0)
    assert not attempt.done()
    finish_create.set()
    with pytest.raises(asyncio.CancelledError):
        await attempt
    sandbox.get_info.assert_not_awaited()
    sandbox.kill.assert_awaited_once()


@pytest.mark.asyncio
async def test_isolated_create_keeps_original_failure_when_no_handle(
    monkeypatch, caplog
):
    error = RuntimeError("provider rejected create")
    monkeypatch.setattr(AsyncSandbox, "create", AsyncMock(side_effect=error))
    with pytest.raises(RuntimeError) as failure:
        await create_isolated_sandbox("pin", timeout=60, sampler_hostname=None)
    assert failure.value is error
    assert "Could not close E2B sandbox" not in caplog.text
