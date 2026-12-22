"""Pinned Qwen4 full-history TITO rendering for text and tools.

The native chat encoder tokenizes control segments and data separately. Neither
the prompt nor a sampled response can safely round-trip through a flat string.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from fireworks.training.sdk import TITOChatRequest, TITOError, TITOParsedAssistant

from training.renderer.tito._errors import renderer_parse_error
from training.renderer.tito._qwen4 import Qwen4Chat
from training.renderer.tito.shared import (
    TITORendererCertification,
    _ensure_tool_call_ids,
    _plain,
    validate_no_dynamic_template_fields,
)
from training.tokenization.contracts import QWEN4_CONTRACT_SHA256
from training.tokenization.segmented import SegmentedFastTokenizer

_DISABLE_THINKING_RENDERER = "qwen4_vl_disable_thinking"


def _tools(request: TITOChatRequest) -> list[dict]:
    """Use the same ordered schema for encoding, replay and argument parsing."""
    wire = request.wire_request
    return _plain(wire.get("tools") if wire is not None else request.tools) or []


class Qwen4TITORenderer:
    """Only sampled control IDs can end reasoning or open a function call."""

    def __init__(self, tokenizer: Any, certification: TITORendererCertification) -> None:
        (self.renderer_id,) = certification.renderer_names
        self.certification_id = certification.certification_id
        self.tokenizer_fingerprint = certification.tokenizer_fingerprint
        self.tokenizer = tokenizer
        self._chat = Qwen4Chat(
            SegmentedFastTokenizer(tokenizer), thinking=self.renderer_id != _DISABLE_THINKING_RENDERER
        )

    def render_conversation_tokens(self, request: TITOChatRequest) -> Sequence[int]:
        validate_no_dynamic_template_fields(request)
        # Canonical history can sort function argument keys. Use the original
        # request order to match the sampled XML parameter order on replay.
        wire = request.wire_request
        messages = _plain(wire.get("messages") if wire is not None else request.messages)
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise TITOError("tito_invalid_request", 400, "Invalid Qwen4 chat history")
        for message in messages:
            parts = message.get("content")
            if parts is None or isinstance(parts, str):
                continue
            if not isinstance(parts, list) or any(
                not (
                    isinstance(p, str)
                    or (isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str))
                )
                for p in parts
            ):
                raise TITOError("tito_invalid_request", 400, "Qwen4 TITO supports text and tool calls only")
        try:
            return tuple(self._chat.render(messages, generate=True, tools=_tools(request)))
        except (TypeError, ValueError, KeyError, AttributeError) as exc:
            raise TITOError("tito_invalid_request", 400, "Invalid Qwen4 chat history") from exc

    def parse_assistant(
        self,
        request: TITOChatRequest,
        completion_ids: Sequence[int],
        completion_text: str,
        finish_reason: str,
    ) -> TITOParsedAssistant:
        del completion_text
        parsed = self._chat.split_reasoning(completion_ids)
        if parsed.reasoning_open and (parsed.terminated or finish_reason != "length"):
            raise renderer_parse_error("Missing Qwen4 reasoning close", reason_code="reasoning_missing_close")
        content, tool_ids = self._chat.split_answer(parsed)
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if self._chat.thinking:
            message["reasoning_content"] = parsed.reasoning
        if tool_ids:
            # TITO may strip EOS. A truncated action must never execute.
            if finish_reason not in ("stop", "tool_calls"):
                raise renderer_parse_error("Incomplete Qwen4 tool action", reason_code="tool_unparsed_boundary")
            # The encoder replays LF framing, so CRLF actions cannot round-trip here.
            functions = self._chat.parse_calls(tool_ids, _tools(request), allow_crlf=False)
            message["tool_calls"] = [{"type": "function", "function": function} for function in functions]
            message = _ensure_tool_call_ids(message, completion_ids)
            return TITOParsedAssistant(message=message, output_kind="tool_calls")
        return TITOParsedAssistant(message=message, output_kind="reasoning" if self._chat.thinking else "text")

    def render_contract_id(self, request: TITOChatRequest) -> str:
        # Tool schema key order affects the prompt.
        contract = [self.certification_id, self.tokenizer_fingerprint, request.model, _tools(request)]
        return hashlib.sha256(json.dumps(contract, ensure_ascii=False).encode()).hexdigest()

    def stop_sequences(self, request: TITOChatRequest) -> None:
        # Both EOS IDs are native stops. Literal BPE text spelling their
        # markers must not turn into a string-level stop.
        return None


def qwen4_certifications() -> tuple[TITORendererCertification, ...]:
    return tuple(
        TITORendererCertification(
            certification_id=f"qwen4-35b-a3b-{effort}@c93e56b8-full-history-v1",
            renderer_names=frozenset({name}),
            tokenizer_fingerprint=QWEN4_CONTRACT_SHA256,
            renderer_factory=Qwen4TITORenderer,
            packaged_contract=True,
        )
        for name, effort in [("qwen4", "high"), ("qwen4_vl", "vl-high"), (_DISABLE_THINKING_RENDERER, "vl-off")]
    )
