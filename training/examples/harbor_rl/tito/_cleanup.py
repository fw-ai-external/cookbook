"""Join in-flight TITO cleanup before releasing its resources."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any


async def finish_before_teardown(operation: Coroutine[Any, Any, None]) -> None:
    """Keep ownership of bounded cleanup while Harbor cancels the harness."""

    task = asyncio.create_task(operation)
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except Exception:
            break
    if cancelled is not None:
        if not task.cancelled() and (error := task.exception()) is not None:
            cancelled.add_note(f"TITO cleanup failed: {type(error).__name__}")
        raise cancelled
    task.result()
