"""Create a VM and verify its network boundary before staging any workload."""

from __future__ import annotations

import asyncio
import logging
import re

from e2b import AsyncSandbox
from e2b.sandbox.sandbox_api import SandboxNetworkOpts

from ...tito._cleanup import finish_before_teardown

logger = logging.getLogger(__name__)
_DENY_ALL = "0.0.0.0/0"
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_SUFFIX = r"[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HOSTNAME = re.compile(rf"(?:{_LABEL}\.)+{_SUFFIX}")
_CREATE_TIMEOUT_SECONDS = 30
_KILL_TIMEOUT_SECONDS = 15


async def _kill_failed_start(sandbox: AsyncSandbox) -> None:
    async with asyncio.timeout(_KILL_TIMEOUT_SECONDS):
        await sandbox.kill()


async def create_isolated_sandbox(
    template: str, *, timeout: int, sampler_hostname: str | None
) -> AsyncSandbox:
    """Open the named sampler only for a VM hosting a trusted sidecar."""
    if sampler_hostname is not None:
        sampler_hostname = sampler_hostname.lower()
        if len(sampler_hostname) > 253 or not _HOSTNAME.fullmatch(sampler_hostname):
            raise ValueError("Isolated E2B requires an exact sampler DNS hostname")
    allow_out = [sampler_hostname] if sampler_hostname is not None else []
    policy: SandboxNetworkOpts = {
        "allow_out": allow_out,
        "deny_out": [_DENY_ALL],
        "dns_servers": [],
        "allow_public_traffic": False,
    }
    sandbox: AsyncSandbox | None = None

    async def create() -> None:
        nonlocal sandbox
        async with asyncio.timeout(_CREATE_TIMEOUT_SECONDS):
            sandbox = await AsyncSandbox.create(
                template=template, secure=True, timeout=timeout, network=policy
            )

    try:
        # Once creation is in flight, retain ownership until E2B returns a
        # handle that can be released. The VM timeout bounds ambiguous creates.
        await finish_before_teardown(create())
        if sandbox is None:
            raise RuntimeError("E2B did not return the sandbox it created")
        actual = (await sandbox.get_info()).network or {}
        if (
            actual.get("allow_out", []) != allow_out
            or actual.get("deny_out") != [_DENY_ALL]
            or actual.get("dns_servers") != []
            or actual.get("allow_public_traffic") is not False
            or actual.get("rules")
            or actual.get("egress_proxy")
        ):
            raise RuntimeError("E2B did not apply the isolated sandbox network policy")
    except BaseException:
        if sandbox is not None:
            try:
                await finish_before_teardown(_kill_failed_start(sandbox))
            except Exception:
                logger.warning(
                    "Could not close E2B sandbox after network validation failure"
                )
        raise
    return sandbox
