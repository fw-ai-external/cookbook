"""Restrict Harbor's model endpoint to text generation and local function tools."""

from __future__ import annotations

import math
from typing import Any, NoReturn

from fireworks.training.sdk import TITOChatRequest, TITOError, TITOSidecar

_FIELDS = frozenset(
    {
        "_tito",
        "max_completion_tokens",
        "max_tokens",
        "messages",
        "model",
        "parallel_tool_calls",
        "store",
        "stream",
        "stream_options",
        "temperature",
        "tool_choice",
        "tools",
        "top_k",
        "top_p",
    }
)
_MESSAGE_FIELDS = {
    "system": frozenset({"role", "content"}),
    "user": frozenset({"role", "content"}),
    "assistant": frozenset(
        {
            "role",
            "content",
            "reasoning_content",
            "tool_calls",
            "provider_specific_fields",
        }
    ),
    "tool": frozenset({"role", "content", "tool_call_id", "name"}),
}
_SAMPLING_INTS = ("max_completion_tokens", "max_tokens", "top_k")
_SAMPLING_NUMBERS = ("temperature", "top_p")


def require_harbor_request_policy() -> None:
    if not callable(getattr(TITOSidecar, "_normalize_chat_request", None)):
        raise RuntimeError("Harbor TITO requires an SDK with request admission support")


def _reject(category: str) -> NoReturn:
    raise TITOError("tito_request_not_allowed", 400, category)


def _validate_message(message: Any) -> None:
    if not isinstance(message, dict):
        _reject("unsupported_message")
    role = message.get("role")
    if not isinstance(role, str) or role not in _MESSAGE_FIELDS:
        _reject("unsupported_message")
    if message.keys() - _MESSAGE_FIELDS[role]:
        _reject("unsupported_message")
    if message.get("provider_specific_fields") not in (None, {"refusal": None}):
        _reject("unsupported_message")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        if not isinstance(content, list) or any(
            not isinstance(part, dict)
            or part.keys() != {"type", "text"}
            or part["type"] != "text"
            or not isinstance(part["text"], str)
            for part in content
        ):
            _reject("unsupported_content")
    for key in ("reasoning_content", "tool_call_id", "name"):
        value = message.get(key)
        if value is not None and not isinstance(value, str):
            _reject("unsupported_message")

    calls = message.get("tool_calls")
    if calls is None:
        return
    if not isinstance(calls, list):
        _reject("unsupported_tool")
    for call in calls:
        if (
            not isinstance(call, dict)
            or call.keys() - {"type", "id", "function", "index"}
            or call.get("type") != "function"
            or not isinstance(call.get("id"), str)
            or ("index" in call and type(call["index"]) is not int)
        ):
            _reject("unsupported_tool")
        function = call.get("function")
        if (
            not isinstance(function, dict)
            or function.keys() - {"name", "arguments"}
            or not isinstance(function.get("name"), str)
            or not isinstance(function.get("arguments"), (str, dict))
        ):
            _reject("unsupported_tool")


def _validate_tool(tool: Any) -> None:
    if (
        not isinstance(tool, dict)
        or tool.keys() != {"type", "function"}
        or tool["type"] != "function"
    ):
        _reject("unsupported_tool")
    function = tool["function"]
    if (
        not isinstance(function, dict)
        or function.keys() - {"name", "description", "parameters", "strict"}
        or not isinstance(function.get("name"), str)
    ):
        _reject("unsupported_tool")
    for key, kind in (("description", str), ("parameters", dict), ("strict", bool)):
        if key in function and not isinstance(function[key], kind):
            _reject("unsupported_tool")


def _validate_harbor_request(payload: Any) -> None:
    if not isinstance(payload, dict) or payload.keys() - _FIELDS:
        _reject("unsupported_field")
    if payload.get("model") not in (None, "policy"):
        _reject("unsupported_model")
    if "_tito" in payload:
        metadata = payload["_tito"]
        if (
            not isinstance(metadata, dict)
            or metadata.keys() - {"call_kind", "classifier_source"}
            or metadata.get("call_kind") not in ("policy", "auxiliary")
            or not isinstance(metadata.get("classifier_source"), str)
        ):
            _reject("invalid_metadata")
    if payload.get("tool_choice") not in (None, "auto"):
        _reject("unsupported_tool")
    for key in ("stream", "parallel_tool_calls", "store"):
        value = payload.get(key)
        if value is not None and type(value) is not bool:
            _reject("unsupported_field")
    stream_options = payload.get("stream_options")
    if stream_options is not None and (
        not isinstance(stream_options, dict)
        or stream_options.keys() - {"include_usage"}
        or type(stream_options.get("include_usage", False)) is not bool
    ):
        _reject("unsupported_field")
    for key in _SAMPLING_INTS:
        if payload.get(key) is not None and type(payload[key]) is not int:
            _reject("unsupported_sampling")
    for key in _SAMPLING_NUMBERS:
        value = payload.get(key)
        if value is not None and (
            type(value) not in (int, float)
            or (type(value) is float and not math.isfinite(value))
        ):
            _reject("unsupported_sampling")
    messages = payload.get("messages")
    if not isinstance(messages, list):
        _reject("unsupported_message")
    for message in messages:
        _validate_message(message)
    tools = payload.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            _reject("unsupported_tool")
        for tool in tools:
            _validate_tool(tool)


class HarborTITOSidecar(TITOSidecar):
    """Use the existing authenticated TITO transport with Harbor's request policy."""

    def _normalize_chat_request(
        self, payload: Any, *, wire_request_body: str | None
    ) -> TITOChatRequest:
        _validate_harbor_request(payload)
        return super()._normalize_chat_request(
            payload, wire_request_body=wire_request_body
        )
