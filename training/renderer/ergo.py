"""Amazon Ergo renderer backed by the tokenizer's HF chat template."""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping
from typing import Any

import torch
from fireworks.training import sdk
from jinja2.exceptions import TemplateError

from training.renderer import register_renderer
from training.renderer.base import (
    ContentPart,
    Message,
    ParseTermination,
    RenderContext,
    RenderedMessage,
    Renderer,
    Role,
    ToolCall,
    ToolSpec,
    TrainOnWhat,
    UnparsedToolCall,
    _parse_tool_call_json,
)
from training.renderer.errors import RendererError
from training.renderer.message_weights import untrained_synthesized_context
from training.renderer.reasoning_fields import original_reasoning_content
from training.renderer.tokenizer import Tokenizer

_CTRL0 = "<ctrl0>"
_CTRL1 = "<ctrl1>"
_CTRL2 = "<ctrl2>"
_CTRL3 = "<ctrl3>"
_CTRL4 = "<ctrl4>"
_STOP = "<ctrl100>"
_EOS = "<eos>"
_WIRE = "_ergo_wire"
_TOOLS = "_ergo_tools"
_SYNTHESIZED = "_ergo_synthesized"
_SUPPORTED_ROLES = frozenset({"system", "developer", "user", "assistant", "tool", "function"})
_TOOL_ROLES = frozenset({"tool", "function"})
_ASSISTANT_THINK_HEADER = f"Assistant{_CTRL0}{_CTRL1}"
_ASSISTANT_NO_THINK_HEADER = f"Assistant{_CTRL0}{_CTRL1}{_CTRL2}"
_USER_SENTINEL = {"role": "user", "content": ""}
_USER_SENTINEL_SUFFIX = f"\nUser{_CTRL0}{_STOP}"


class ErgoRenderer(Renderer):
    _preserves_explicit_empty_system_with_tools = True

    def __init__(self, tokenizer: Tokenizer, *, enable_thinking: bool = True) -> None:
        super().__init__(tokenizer)
        if not getattr(tokenizer, "chat_template", None):
            raise RendererError("Ergo requires its tokenizer chat_template.jinja")
        self.enable_thinking = enable_thinking

    @property
    def has_extension_property(self) -> bool:
        # Ergo preserves reasoning history and satisfies prefix extension for
        # standard conversations (leading system/developer or none). Its HF
        # template only drops the default system preamble if the very first
        # system/developer turn appears after an assistant turn.
        return True

    def _render_default_system_wire(self, tools: list[dict[str, Any]] | None = None) -> str:
        wire = self._template([_USER_SENTINEL], **({"tools": tools} if tools else {}))
        if not wire.endswith(_USER_SENTINEL_SUFFIX):
            raise RendererError("Unexpected Ergo template default system preamble")
        return wire[: -len(_USER_SENTINEL_SUFFIX)]

    @functools.cached_property
    def _default_system_wire(self) -> str:
        return self._render_default_system_wire()

    @functools.cached_property
    def _marker_ids(self) -> dict[str, int]:
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        resolved: dict[str, int] = {}
        for marker in (_CTRL0, _CTRL1, _CTRL2, _CTRL3, _CTRL4, _STOP, _EOS):
            ids = self.tokenizer.encode(marker, add_special_tokens=False)
            if len(ids) != 1 or ids[0] == unk_id:
                raise RendererError(f"Ergo marker {marker!r} must encode as one known token")
            resolved[marker] = int(ids[0])
        return resolved

    def get_stop_sequences(self) -> list[int]:
        return [self._marker_ids[_STOP]]

    def _template(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=self.enable_thinking,
                **kwargs,
            )
        except TemplateError as exc:
            raise RendererError(f"Ergo chat template rendering failed: {exc}") from exc

    def _encode(self, text: str) -> sdk.EncodedTextChunk:
        return sdk.EncodedTextChunk(tokens=self.tokenizer.encode(text, add_special_tokens=False))

    def to_openai_message(self, message: Message) -> dict[str, Any]:
        if message.get("unparsed_tool_calls"):
            raise RendererError("Cannot render malformed Ergo tool calls")
        role = message["role"]
        if role not in _SUPPORTED_ROLES:
            raise RendererError(f"Unsupported Ergo chat role: {role}")
        raw: dict[str, Any] = {k: message[k] for k in ("role", "name", "tool_call_id") if k in message}
        content = message["content"]
        if isinstance(content, str):
            raw["content"] = content
        else:
            text_parts: list[dict[str, str]] = []
            thinking_parts: list[str] = []
            for part in content:
                if part["type"] == "thinking":
                    thinking_parts.append(part["thinking"])
                elif part["type"] == "text":
                    text_parts.append({"type": "text", "text": part["text"]})
                else:
                    raise RendererError(f"Ergo supports text content only, got {part['type']}")
            raw["content"] = text_parts
            if thinking_parts:
                raw["reasoning_content"] = "".join(thinking_parts)
        has_original, reasoning = original_reasoning_content(message)
        if has_original:
            raw["reasoning_content"] = reasoning
        if message.get("tool_calls"):
            raw["tool_calls"] = []
            for call in message["tool_calls"]:
                try:
                    args = json.loads(call.function.arguments) if call.function.arguments else {}
                except json.JSONDecodeError as exc:
                    raise RendererError("Ergo tool arguments must be a JSON object") from exc
                if not isinstance(args, dict):
                    raise RendererError("Ergo tool arguments must be a JSON object")
                raw["tool_calls"].append(
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": args},
                    }
                )
        return raw

    def _prepare(self, messages: list[Message]) -> list[Message]:
        pending_tools: list[dict[str, Any]] | None = None
        working = list(messages)
        if working and _TOOLS in working[0]:
            carrier = working.pop(0)
            pending_tools = carrier[_TOOLS]
            if carrier.get("content"):
                restored: Message = {"role": "system", "content": carrier["content"]}
                if "trainable" in carrier:
                    restored["trainable"] = carrier["trainable"]
                working.insert(0, restored)

        reordered: list[Message] = []
        idx = 0
        while idx < len(working):
            message = working[idx]
            reordered.append(message)
            idx += 1
            if message["role"] == "assistant" and message.get("tool_calls"):
                results: list[Message] = []
                while idx < len(working) and working[idx]["role"] in _TOOL_ROLES:
                    results.append(working[idx])
                    idx += 1
                if results:
                    call_ids = list(dict.fromkeys(call.id for call in message["tool_calls"] if call.id is not None))
                    call_id_set = set(call_ids)
                    for call_id in call_ids:
                        reordered.extend(r for r in results if r.get("tool_call_id") == call_id)
                    reordered.extend(r for r in results if r.get("tool_call_id") not in call_id_set)

        first_sys_idx = next((i for i, m in enumerate(reordered) if m["role"] in {"system", "developer"}), None)
        if first_sys_idx is None:
            wire = self._render_default_system_wire(pending_tools) if pending_tools else self._default_system_wire
            reordered.insert(0, {"role": "system", "content": "", _WIRE: wire, _SYNTHESIZED: True})
        elif pending_tools:
            first_sys = reordered[first_sys_idx]
            wire = self._template([self.to_openai_message(first_sys)], tools=pending_tools)
            reordered[first_sys_idx] = {**first_sys, _WIRE: wire, _SYNTHESIZED: False}
        return untrained_synthesized_context(reordered)

    def build_generation_prompt(
        self,
        messages: list[Message],
        role: Role = "assistant",
        prefill: str | None = None,
    ) -> sdk.ModelInput:
        if role != "assistant":
            raise RendererError("Ergo generation requires the assistant role")
        return super().build_generation_prompt(self._prepare(messages), role, prefill)

    def build_supervised_example(
        self,
        messages: list[Message],
        train_on_what: TrainOnWhat = TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    ) -> tuple[sdk.ModelInput, torch.Tensor]:
        prepared = self._prepare(messages)
        model_input, weights = super().build_supervised_example(prepared, train_on_what)
        if train_on_what == TrainOnWhat.ALL_TOKENS:
            offset = 0
            for index, message in enumerate(prepared):
                rendered = self.render_message(message, RenderContext(idx=index, is_last=index == len(prepared) - 1))
                length = sum(
                    chunk.length for chunk in ([rendered.header] if rendered.header else []) + rendered.output
                )
                if message.get(_SYNTHESIZED):
                    weights[offset : offset + length] = 0
                offset += length
        return model_input, weights

    def _get_generation_suffix(self, role: Role, ctx: RenderContext) -> list[int]:
        prefix = "\n" if ctx.idx > 0 else ""
        header = _ASSISTANT_THINK_HEADER if self.enable_thinking else _ASSISTANT_NO_THINK_HEADER
        return self.tokenizer.encode(prefix + header, add_special_tokens=False)

    def render_message(self, message: Message, ctx: RenderContext) -> RenderedMessage:
        prefix = "\n" if ctx.idx > 0 else ""
        if _WIRE in message:
            wire = message[_WIRE]
            if message.get(_SYNTHESIZED):
                return RenderedMessage(header=self._encode(prefix + wire), output=[])
            header = wire.split(_CTRL0, 1)[0] + _CTRL0
            return RenderedMessage(header=self._encode(prefix + header), output=[self._encode(wire[len(header) :])])
        raw = self.to_openai_message(message)
        wire = self._template([raw])
        if raw["role"] not in {"system", "developer"}:
            default_prefix = self._default_system_wire + "\n"
            if not wire.startswith(default_prefix):
                raise RendererError("Unexpected Ergo template default system prefix")
            wire = wire[len(default_prefix) :]
        if raw["role"] == "assistant":
            if not self.enable_thinking and wire.startswith(_ASSISTANT_NO_THINK_HEADER):
                header = _ASSISTANT_NO_THINK_HEADER
            else:
                header = _ASSISTANT_THINK_HEADER
        else:
            header = wire.split(_CTRL0, 1)[0] + _CTRL0
        return RenderedMessage(header=self._encode(prefix + header), output=[self._encode(wire[len(header) :])])

    def create_conversation_prefix_with_tools(self, tools: list[ToolSpec], system_prompt: str = "") -> list[Message]:
        if not tools:
            return [{"role": "system", "content": system_prompt}] if system_prompt else []
        wrapped_tools = [
            dict(tool) if isinstance(tool.get("function"), Mapping) else {"type": "function", "function": dict(tool)}
            for tool in tools
        ]
        return [{"role": "system", "content": system_prompt, _TOOLS: wrapped_tools}]

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        markers = self._marker_ids
        ctrl0 = markers[_CTRL0]
        ctrl1 = markers[_CTRL1]
        ctrl2 = markers[_CTRL2]
        ctrl3 = markers[_CTRL3]
        ctrl4 = markers[_CTRL4]
        stop = markers[_STOP]
        eos = markers[_EOS]

        stop_count = response.count(stop)
        if stop_count == 1 and response[-1] == stop:
            termination = ParseTermination.STOP_SEQUENCE
            body_tokens = response[:-1]
        elif stop_count > 0:
            termination = ParseTermination.MALFORMED
            body_tokens = response[: response.index(stop)]
        elif response and response[-1] == eos and response.count(eos) == 1:
            termination = ParseTermination.EOS
            body_tokens = response[:-1]
        else:
            termination = ParseTermination.MALFORMED
            body_tokens = response

        state = "reasoning" if self.enable_thinking else "content"
        buf: list[int] = []
        parts: list[ContentPart] = []
        tool_calls: list[ToolCall] = []
        unparsed: list[UnparsedToolCall] = []

        def flush() -> None:
            if not buf:
                return
            text = self.tokenizer.decode(buf, skip_special_tokens=False)
            buf.clear()
            if not text:
                return
            if state == "reasoning":
                parts.append({"type": "thinking", "thinking": text})
            elif state == "content":
                parts.append({"type": "text", "text": text})

        for tok in body_tokens:
            if state == "reasoning":
                if tok == ctrl2:
                    flush()
                    state = "content"
                elif tok not in (ctrl0, ctrl1, ctrl3, ctrl4, eos):
                    buf.append(tok)
            elif state == "content":
                if tok == ctrl1:
                    flush()
                    state = "reasoning"
                elif tok == ctrl3:
                    flush()
                    state = "tool"
                elif tok not in (ctrl0, ctrl2, ctrl4, eos):
                    buf.append(tok)
            else:
                if tok == ctrl4:
                    raw_json = self.tokenizer.decode(buf, skip_special_tokens=False)
                    buf.clear()
                    parsed = _parse_tool_call_json(raw_json, f"{_CTRL3}{raw_json}{_CTRL4}")
                    if isinstance(parsed, ToolCall):
                        tool_calls.append(parsed)
                    else:
                        unparsed.append(parsed)
                        termination = ParseTermination.MALFORMED
                    state = "content"
                else:
                    buf.append(tok)

        if state == "tool":
            raw_json = self.tokenizer.decode(buf, skip_special_tokens=False)
            unparsed.append(UnparsedToolCall(raw_text=f"{_CTRL3}{raw_json}", error="Unclosed tool call"))
            termination = ParseTermination.MALFORMED
        else:
            flush()

        message: Message = {"role": "assistant", "content": parts}
        if tool_calls:
            message["tool_calls"] = tool_calls
        if unparsed:
            message["unparsed_tool_calls"] = unparsed
        return message, termination


register_renderer(
    "ergo",
    lambda tokenizer, image_processor=None: ErgoRenderer(tokenizer, enable_thinking=True),
)
register_renderer(
    "ergo_disable_thinking",
    lambda tokenizer, image_processor=None: ErgoRenderer(tokenizer, enable_thinking=False),
)
