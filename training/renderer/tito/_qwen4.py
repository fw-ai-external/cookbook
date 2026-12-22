"""Qwen4's chat and response format, shared by training and TITO."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from training.renderer.tito._errors import renderer_parse_error
from training.renderer.tito._qwen4_tools import parse_tool_calls
from training.renderer.tito._vendored.qwen4.encoding_qwen4 import Qwen4ChatEncoder, TokenizerProtocol
from training.tokenization.contracts import QWEN4_FIRST_SPECIAL_ID


@dataclass(frozen=True)
class Completion:
    reasoning: str
    answer_ids: list[int]
    terminated: bool
    reasoning_open: bool = False


class Qwen4Chat:
    """Keep protocol markers separate from literal text in both directions."""

    def __init__(
        self, segments: TokenizerProtocol, *, thinking: bool, render_tokens: Callable[..., list[int]] | None = None
    ) -> None:
        self.segments = segments
        self.thinking = thinking
        self._render_tokens = render_tokens or Qwen4ChatEncoder(segments).render_tokens
        self.end = self.control("<|im_end|>")
        self.close = self.control("</think>")
        self._eos = (self.end, self.control("<|endoftext|>"))
        self._call = self.control("<tool_call>")
        self._end_call = self.control("</tool_call>")

    def control(self, marker: str) -> int:
        ids = self.segments.tokenize_segment(marker, allow_special=True)
        if len(ids) != 1:
            raise ValueError(f"Expected one Qwen4 control token for {marker!r}")
        return ids[0]

    def render(self, messages: list[dict], *, generate: bool, tools: list[dict] | None = None) -> list[int]:
        return self._render_tokens(
            messages,
            tools=tools,
            add_generation_prompt=generate,
            preserve_thinking=True,
            enable_thinking=self.thinking,
        )

    def split_reasoning(self, response: Sequence[int]) -> Completion:
        """Split sampled IDs before decoding. Callers decide whether a stop is complete."""
        ids = list(response)
        terminated = bool(ids and ids[-1] in self._eos)
        if terminated:
            ids.pop()
        if any(
            token >= QWEN4_FIRST_SPECIAL_ID and token not in (self.close, self._call, self._end_call) for token in ids
        ):
            raise renderer_parse_error("Unexpected Qwen4 control token", reason_code="unexpected_control")
        reasoning = ""
        if self.thinking:
            close = ids.index(self.close) if self.close in ids else len(ids)
            if any(token in (self._call, self._end_call) for token in ids[:close]):
                raise renderer_parse_error(
                    "Qwen4 tool boundary inside reasoning", reason_code="tool_unparsed_boundary"
                )
            reasoning = self.segments.decode(ids[:close])
            if close == len(ids):
                return Completion(reasoning, [], terminated, reasoning_open=True)
            ids = ids[close + 1 :]
        return Completion(reasoning, ids, terminated)

    def split_answer(self, completion: Completion) -> tuple[str, list[int]]:
        """Keep validated reasoning available even if the subsequent action is invalid."""
        ids = completion.answer_ids
        if self.close in ids:
            raise renderer_parse_error("Unexpected Qwen4 reasoning close", reason_code="reasoning_close_without_open")
        first = ids.index(self._call) if self._call in ids else len(ids)
        if self._end_call in ids[:first]:
            raise renderer_parse_error("Unexpected Qwen4 tool close", reason_code="tool_unparsed_boundary")
        return self.segments.decode(ids[:first]), ids[first:]

    def parse_calls(self, tool_ids: list[int], specs: list[dict] | None, *, allow_crlf: bool) -> list[dict[str, str]]:
        return parse_tool_calls(
            tool_ids, self._call, self._end_call, self.segments.decode, specs, allow_crlf=allow_crlf
        )
