"""One independent, observable agent attempt per Cookbook rollout."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from training.renderer.base import get_text_content
from training.utils.rl.rollout import (
    RolloutRun,
    RolloutSample,
    single_turn_renderer_rollout,
)
from training.utils.rl.rollout.setup import RolloutFnFactory, RolloutSetup
from training.utils.supervised import (
    build_renderer,
    build_tool_prefixed_messages,
    renderer_declares_tools,
)


@dataclass(frozen=True)
class Score:
    reward: float
    checks: dict[str, Any] = field(default_factory=dict)
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentTurn:
    message: dict
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int


_SECRET = re.compile(
    r"^(authorization|api[_-]?key|password|secret|access_token|cookie)$", re.I
)


def _redact(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return {
            k: "[redacted]" if _SECRET.match(str(k)) else _redact(v, key)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(v, key) for v in value]
    if isinstance(value, str) and key:
        return value.replace(key, "[redacted]")
    return value


class _UnusableTurn(Exception):
    """A failed sample must invalidate the entire attempt."""


class Attempt:
    """Trusted runner context. Only chat requests cross the sandbox boundary."""

    def __init__(self, setup: RolloutSetup, renderer: Any, root: Path, max_turns: int):
        self.id = uuid.uuid4().hex
        self.directory = root / self.id
        self.directory.mkdir(mode=0o700, parents=True)
        self._setup = setup
        self._renderer = renderer
        self._limit = max_turns
        self._lock = asyncio.Lock()
        self._segments: list[RolloutSample] = []
        self._invalid = False

    def record(self, event: str, **data: Any) -> None:
        """Append before proceeding, including events from unsuccessful attempts."""
        entry = {"time_ns": time.time_ns(), "event": event, "data": data}
        line = json.dumps(_redact(entry, self._setup.api_key), allow_nan=False)
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as output:
            output.write(line + "\n")

    async def chat(
        self, messages: list[dict], *, tools: list[dict] | None = None
    ) -> AgentTurn:
        """Sample one assistant turn. Only generated tokens receive loss."""
        async with self._lock:
            if self._invalid or len(self._segments) >= self._limit:
                self._invalid = True
                raise _UnusableTurn("turn budget exhausted or prior sample failed")
            self._invalid = True
            turn = len(self._segments)
            self.record("request", turn=turn, messages=messages, tools=tools)
            if not messages or any(
                m.get("content") is not None and not isinstance(m["content"], str)
                for m in messages
            ):
                raise ValueError("expected nonempty text chat history")
            if tools and (
                not renderer_declares_tools(self._renderer)
                or any(not isinstance(t.get("function"), dict) for t in tools)
            ):
                raise ValueError("expected supported OpenAI function tool declarations")
            encoded = build_tool_prefixed_messages(
                messages, renderer=self._renderer, tools=tools
            )

            parsed = []

            def capture(_, message, ok):
                parsed.append((message, ok))
                return 0.0  # Replaced with the verifier reward after the last turn.

            async def sample(tokens, **kwargs):
                results = await self._setup.sampler.sample_with_prompt_tokens(
                    tokens, **kwargs
                )
                if results and (
                    results[0].prompt_len != len(tokens)
                    or list(results[0].full_tokens[: len(tokens)]) != list(tokens)
                ):
                    raise _UnusableTurn("sampler prompt mismatch")
                return results

            run = await single_turn_renderer_rollout(
                {},
                renderer=self._renderer,
                message_builder=lambda _: encoded,
                sample_with_prompt_tokens=sample,
                reward_fn=capture,
                sample_kwargs=self._setup.sample_kwargs,
                tokenizer=self._setup.tokenizer,
            )
            if not run:
                raise _UnusableTurn("empty sample or missing token evidence")
            (segment,) = run.segments
            if any(lp is None or not math.isfinite(lp) for lp in segment.logprobs):
                raise _UnusableTurn("missing or non-finite sampling log probability")
            message, clean = parsed[0]
            self.record(
                "tokens",
                turn=turn,
                tokens=segment.tokens,
                mask=segment.loss_mask,
                logprobs=segment.logprobs,
                finish=segment.finish_reason,
                parsed=clean,
            )
            errors = [item.error for item in message.get("unparsed_tool_calls", [])]
            if errors:
                self.record("tool_parse_error", turn=turn, errors=errors)
                raise _UnusableTurn("malformed tool call")
            if not clean:
                if segment.finish_reason == "length":
                    raise _UnusableTurn("truncated assistant completion")
                raise _UnusableTurn("unclean assistant completion")
            reply = {"role": "assistant", "content": get_text_content(message)}
            calls = message.get("tool_calls")
            if calls:
                reply["tool_calls"] = [
                    {
                        "id": call.id or f"call_{turn}_{i}",
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for i, call in enumerate(calls)
                ]
            self.record("response", turn=turn, message=reply)
            self._segments.append(segment)
            self._invalid = False
            n = sum(segment.loss_mask)
            return AgentTurn(
                reply,
                "tool_calls" if calls else segment.finish_reason,
                len(segment.tokens) - n,
                n,
            )


def agent_rollouts(
    agent: Callable[[dict, Attempt], Awaitable[Any]],
    verify: Callable[[dict, Any, Attempt], Awaitable[Score | None]],
    *,
    traces: Path,
    renderer_name: str = "",
    max_turns: int = 32,
    timeout: float = 1800,
) -> RolloutFnFactory:
    """Bind an agent and trusted grader without owning the sampler or scheduler."""
    if max_turns < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("max_turns and timeout must be positive")

    def factory(setup: RolloutSetup):
        renderer = build_renderer(
            setup.tokenizer,
            setup.tokenizer_id,
            renderer_name,
            load_image_processor=False,
            base_model=setup.base_model,
        )

        async def rollout(row: dict, **context) -> RolloutRun | None:
            attempt = Attempt(setup, renderer, traces, max_turns)
            status = "failed"
            try:
                attempt.record(
                    "start", model=setup.model, task_id=row.get("id"), context=context
                )
                async with asyncio.timeout(timeout):
                    result = await agent(row, attempt)
                    if attempt._invalid or not attempt._segments:
                        raise _UnusableTurn("no complete trajectory")
                    score = await verify(row, result, attempt)
                    if score is None:
                        status = "ungraded"
                        return None
                    if not math.isfinite(score.reward):
                        raise ValueError("non-finite verifier reward")
                    attempt.record("score", **asdict(score))
                    for segment in attempt._segments:
                        segment.reward = float(score.reward)
                    status = "returned"
                    return RolloutRun(
                        segments=attempt._segments, metadata={"attempt_id": attempt.id}
                    )
            except _UnusableTurn as exc:
                status = "dropped"
                attempt.record("drop", reason=str(exc))
                return None
            except asyncio.CancelledError:
                status = "cancelled"
                raise
            except Exception as exc:
                attempt.record("error", kind=type(exc).__name__)
                raise
            finally:
                attempt.record("end", status=status, turns=len(attempt._segments))

        return rollout

    return factory
