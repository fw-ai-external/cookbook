"""Read files through E2B's unbuffered filesystem API."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from .._files import ArtifactSourceUnavailable


async def _e2b_stream(
    filesystem: Any, path: str, *, timeout: int, user: str
) -> AsyncGenerator[bytes, None]:
    # lazy: E2B is an optional Harbor provider.
    from e2b.exceptions import (
        FileNotFoundException,
        SandboxNotFoundException,
        SandboxNotRunningException,
    )

    try:
        source = await filesystem.read(
            path, format="stream", request_timeout=timeout, user=user
        )
        async with aclosing(source):
            async for block in source:
                yield block
    except FileNotFoundException as exc:
        raise FileNotFoundError("E2B artifact file is missing") from exc
    except (SandboxNotFoundException, SandboxNotRunningException) as exc:
        raise ArtifactSourceUnavailable(
            "Harbor E2B agent sandbox is unavailable"
        ) from exc
