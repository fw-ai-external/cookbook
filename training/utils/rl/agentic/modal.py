"""Run a text chat CLI with one network-isolated Modal Sandbox per attempt."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterable, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .runner import Attempt

_RELAY = Path(__file__).with_name("_relay.py")


async def _drive(
    lines: AsyncIterable[str],
    send: Callable[[dict], Awaitable[None]],
    attempt: Attempt,
    artifacts: tuple[str, ...],
) -> dict[str, str]:
    """Treat all sandbox output as untrusted. Only the trainer can set rewards."""
    files = {}
    size = 0
    code = None
    async for line in lines:
        size += len(line)
        if size > 64 * 1024**2 or code is not None:
            raise ValueError("invalid or excessive sandbox output")
        kind, data = json.loads(line)
        if kind == "chat":
            if data.get("stream") or data.get("n", 1) != 1:
                raise ValueError(
                    "only non-streaming single-sample requests are supported"
                )
            turn = await attempt.chat(data["messages"], tools=data.get("tools"))
            await send(
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": data.get("model", "policy"),
                    "choices": [
                        {
                            "index": 0,
                            "message": turn.message,
                            "finish_reason": turn.finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": turn.prompt_tokens,
                        "completion_tokens": turn.completion_tokens,
                        "total_tokens": turn.prompt_tokens + turn.completion_tokens,
                    },
                }
            )
        elif kind == "output":
            attempt.record("cli_output", text=data)
        elif kind == "artifact":
            name, text = data
            if name not in artifacts or name in files or not isinstance(text, str):
                raise ValueError("unexpected artifact")
            attempt.record("artifact", name=name, text=text)
            files[name] = text
        elif kind == "exit":
            code = int(data)
            attempt.record("cli_exit", code=code)
        else:
            raise ValueError("unexpected sandbox event")
    if code != 0:
        raise RuntimeError(f"agent failed or lost connection (exit {code})")
    if set(files) != set(artifacts):
        raise RuntimeError("missing required agent artifacts")
    return files


@dataclass(frozen=True)
class ModalAgent:
    """Supply a prepared image, an existing Modal app and an argv builder."""

    app: Any
    image: Any
    command: Callable[[dict], list[str]]
    artifacts: tuple[str, ...] = ()
    workdir: str = "/workspace"
    timeout: int = 1800
    cpu: float = 2
    memory: int = 4096
    mini_swe: bool = False
    collect: Callable[[Any, dict, Attempt], Awaitable[dict[str, str]]] | None = None
    """Optional evidence collection after CLI exit and before sandbox teardown."""

    async def __call__(self, row: dict, attempt: Attempt) -> dict[str, str]:
        import modal

        config = {
            "argv": self.command(row),
            "artifacts": self.artifacts,
            "mini_swe": self.mini_swe,
        }
        sandbox = await modal.Sandbox.create.aio(
            app=self.app,
            image=self.image,
            timeout=self.timeout,
            cpu=self.cpu,
            memory=self.memory,
            workdir=self.workdir,
            block_network=True,
        )
        try:
            attempt.record("sandbox", sandbox_id=sandbox.object_id)
            process = await sandbox.exec.aio(
                "python3",
                "-u",
                "-c",
                _RELAY.read_text(),
                bufsize=1,
                timeout=self.timeout,
            )

            async def send(body: dict) -> None:
                data = (json.dumps(body) + "\n").encode()
                for i in range(0, len(data), 32768):
                    process.stdin.write(data[i : i + 32768])
                    await process.stdin.drain.aio()

            await send(config)
            files = await _drive(process.stdout, send, attempt, self.artifacts)
            if await process.wait.aio():
                raise RuntimeError("sandbox relay failed")
            if self.collect is not None:
                evidence = await self.collect(sandbox, row, attempt)
                if evidence.keys() & files.keys():
                    raise ValueError("collector cannot replace agent artifacts")
                files.update(evidence)
            return files
        finally:
            await sandbox.terminate.aio()
