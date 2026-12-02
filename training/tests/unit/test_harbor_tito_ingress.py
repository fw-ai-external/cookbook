"""Validate wire shapes for the isolated Harbor model endpoint."""

from __future__ import annotations

import pytest

from fireworks.training.sdk import TITOError, TITOSidecar
from training.examples.harbor_rl.tito import _ingress

_USER = {"role": "user", "content": "fixture"}
_FUNCTION = {"type": "function", "function": {"name": "tool", "parameters": {}}}
_TOOL_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "tool", "arguments": "{}"},
}
_TOOL_RESULT = {"role": "tool", "tool_call_id": "call_1", "content": "fixture"}


@pytest.mark.parametrize(
    "fields",
    [
        {
            "_tito": {"call_kind": "policy", "classifier_source": "pi_policy_hook"},
            "max_completion_tokens": 64,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "fixture"}]}
            ],
        },
        {"max_tokens": 64, "stream": True, "tool_choice": "auto"},
        {"max_tokens": 64},
        {
            "max_tokens": 64,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "tool_choice": "auto",
            "messages": [
                _USER,
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "",
                    "tool_calls": [_TOOL_CALL],
                },
                {**_TOOL_RESULT, "name": "tool"},
            ],
        },
    ],
)
def test_harbor_request_preserves_existing_wire_fields(fields):
    payload = {"model": "policy", "messages": [_USER], "tools": [_FUNCTION], **fields}
    sidecar = object.__new__(_ingress.HarborTITOSidecar)
    assert sidecar._normalize_chat_request(
        payload, wire_request_body=None
    ) == TITOSidecar._normalize_chat_request(sidecar, payload, wire_request_body=None)


@pytest.mark.parametrize(
    ("fields", "category"),
    [
        ({"unsupported_fixture_field": "fixture"}, "unsupported_field"),
        ({"_tito": {"call_kind": "policy", "other": "fixture"}}, "invalid_metadata"),
        ({"model": "different-model"}, "unsupported_model"),
        ({"stream": "true"}, "unsupported_field"),
        ({"store": 0}, "unsupported_field"),
        ({"parallel_tool_calls": {}}, "unsupported_field"),
        ({"tool_choice": {"type": "other"}}, "unsupported_tool"),
        ({"stream_options": {"unused": True}}, "unsupported_field"),
        ({"top_p": True}, "unsupported_sampling"),
        ({"top_k": 1.5}, "unsupported_sampling"),
        ({"temperature": float("inf")}, "unsupported_sampling"),
        (
            {"messages": [{"role": "unsupported", "content": "fixture"}]},
            "unsupported_message",
        ),
        (
            {"messages": [{"role": "user", "content": [{"type": "non_text"}]}]},
            "unsupported_content",
        ),
        ({"tools": [{"type": "unsupported"}]}, "unsupported_tool"),
        (
            {
                "messages": [
                    {"role": "assistant", "tool_calls": [{**_TOOL_CALL, "index": {}}]}
                ]
            },
            "unsupported_tool",
        ),
        (
            {
                "messages": [
                    {"role": "assistant", "tool_calls": [{"type": "unsupported"}]}
                ]
            },
            "unsupported_tool",
        ),
    ],
)
def test_harbor_request_rejection_uses_fixed_categories(fields, category):
    sidecar = object.__new__(_ingress.HarborTITOSidecar)
    with pytest.raises(TITOError, match=f"^{category}$") as rejected:
        sidecar._normalize_chat_request(
            {"messages": [_USER], **fields}, wire_request_body=None
        )
    assert rejected.value.code == "tito_request_not_allowed"


def test_harbor_request_policy_requires_sdk_admission_seam(monkeypatch):
    monkeypatch.delattr(TITOSidecar, "_normalize_chat_request")
    with pytest.raises(RuntimeError, match="request admission support"):
        _ingress.require_harbor_request_policy()
