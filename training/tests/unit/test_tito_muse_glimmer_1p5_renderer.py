"""Tests for the pinned Muse Glimmer 1.5 (30B) TITO renderer certification."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from fireworks.training.sdk import TITOChatRequest, TITOError
from training.renderer.tito import (
    MuseGlimmer1p5TITORenderer,
    build_sidecar_tito_renderer,
    get_tito_renderer_certification,
)
from training.renderer.tito import shared as tito_shared
from training.renderer.tito.muse_glimmer_1p5 import (
    MUSE_GLIMMER_1P5_EFFORT_RENDERERS,
    MUSE_GLIMMER_1P5_RENDERER_NAME,
    MUSE_GLIMMER_1P5_TOKENIZER_FINGERPRINT,
    muse_glimmer_1p5_certifications,
)

_TOOL_COMPLETION = (
    " to=self<|message|>The user wants Tokyo weather. Call the tool."
    "<|eom|><|start|>assistant to=weather.get<|message|>"
    '<atem:function_calls>\n<atem:invoke name="weather.get">\n'
    '<atem:parameter name="city">Tokyo</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)

_COMMENTARY_COMPLETION = (
    " to=self<|message|>Plan it.<|eom|>"
    "<|start|>assistant to=commentary<|message|>Working on it."
)

_TERMINAL_COMPLETION = (
    " to=self<|message|>Simple.<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>"
)


class _Glimmer1p5Tokenizer:
    special_tokens_map: dict[str, str] = {}
    chat_template = "test-template"
    _pieces = {
        200008: "<|eot|>",
        200007: "<|eom|>",
        200006: "<|start|>",
        200023: "<|message|>",
    }
    _specials = {piece: token for token, piece in _pieces.items()}

    def __init__(self) -> None:
        self.render_calls: list[tuple[list[dict], dict]] = []

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        tokens: list[int] = []
        index = 0
        while index < len(text):
            for marker, marker_token in self._specials.items():
                if text.startswith(marker, index):
                    tokens.append(marker_token)
                    index += len(marker)
                    break
            else:
                tokens.append(1000 + ord(text[index]))
                index += 1
        return tokens

    def decode(self, tokens: list[int]) -> str:
        return "".join(
            self._pieces[token] if token in self._pieces else chr(token - 1000) for token in tokens
        )

    def apply_chat_template(self, messages: list[dict], **kwargs):
        self.render_calls.append((messages, kwargs))
        if kwargs["tokenize"]:
            return [90, 91]
        return "".join(str(message.get("content") or "") for message in messages)


def _certification(effort: str = "xhigh"):
    for certification in muse_glimmer_1p5_certifications():
        if certification.certification_id == f"muse-glimmer-1p5-30b-{effort}@4bc2b405-v1":
            return certification
    raise AssertionError(f"no certification for {effort!r}")


def _renderer(effort: str = "xhigh") -> tuple[MuseGlimmer1p5TITORenderer, _Glimmer1p5Tokenizer]:
    tokenizer = _Glimmer1p5Tokenizer()
    return (
        MuseGlimmer1p5TITORenderer(
            tokenizer,
            certification=_certification(effort),
            reasoning_effort=effort,
        ),
        tokenizer,
    )


def _tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "weather.get",
                "description": "Look up weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]


def test_certifications_cover_default_and_all_effort_tiers(monkeypatch) -> None:
    tokenizer = _Glimmer1p5Tokenizer()
    monkeypatch.setattr(
        tito_shared,
        "_tokenizer_fingerprint",
        lambda _tok: MUSE_GLIMMER_1P5_TOKENIZER_FINGERPRINT,
    )
    default_cert = get_tito_renderer_certification(MUSE_GLIMMER_1P5_RENDERER_NAME, tokenizer)
    assert default_cert.certification_id == "muse-glimmer-1p5-30b-xhigh@4bc2b405-v1"
    sample_req = TITOChatRequest(messages=({"role": "user", "content": "hi"},))
    for name in MUSE_GLIMMER_1P5_EFFORT_RENDERERS:
        renderer = build_sidecar_tito_renderer(tokenizer, name)
        assert isinstance(renderer, MuseGlimmer1p5TITORenderer)
        expected_id = MUSE_GLIMMER_1P5_RENDERER_NAME if name == "muse_glimmer_1p5_xhigh" else name
        assert renderer.renderer_id == expected_id
        assert renderer.stop_sequences(sample_req) == ("<|eot|>",)


def test_mismatched_fingerprint_rejected(monkeypatch) -> None:
    tokenizer = _Glimmer1p5Tokenizer()
    monkeypatch.setattr(tito_shared, "_tokenizer_fingerprint", lambda _tok: "0" * 64)
    with pytest.raises(ValueError, match="tokenizer does not match TITO certification"):
        build_sidecar_tito_renderer(tokenizer, MUSE_GLIMMER_1P5_RENDERER_NAME)


def test_render_pins_reasoning_effort_and_suppresses_current_date() -> None:
    renderer, tokenizer = _renderer("high")
    request = TITOChatRequest(
        messages=({"role": "user", "content": "weather?"},),
        tools=_tools(),
    )
    tokens = renderer.render_conversation_tokens(request)
    assert tokens == (90, 91)
    assert len(tokenizer.render_calls) == 1
    _messages, kwargs = tokenizer.render_calls[0]
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["current_date"] is None
    assert kwargs["add_generation_prompt"] is True
    assert kwargs["tokenize"] is True


def test_dynamic_template_fields_rejected() -> None:
    renderer, _tokenizer = _renderer("xhigh")
    request = TITOChatRequest(
        messages=({"role": "user", "content": "hi"},),
        sampling_fields={"reasoning_effort": "low"},
    )
    with pytest.raises(TITOError, match="tito_invalid_request|fixed by the certified"):
        renderer.render_conversation_tokens(request)


def test_parse_tool_commentary_and_terminal_completions() -> None:
    renderer, tokenizer = _renderer("xhigh")
    tool_req = TITOChatRequest(
        messages=({"role": "user", "content": "weather?"},),
        tools=_tools(),
    )
    parsed_tool = renderer.parse_assistant(
        tool_req,
        tokenizer.encode(_TOOL_COMPLETION),
        "",
        "stop",
    )
    assert parsed_tool.output_kind == "tool_calls"
    assert parsed_tool.message["reasoning_content"] == "The user wants Tokyo weather. Call the tool."
    assert parsed_tool.message["tool_calls"][0]["function"]["name"] == "weather.get"
    assert json.loads(parsed_tool.message["tool_calls"][0]["function"]["arguments"]) == {"city": "Tokyo"}

    parsed_commentary = renderer.parse_assistant(
        tool_req,
        tokenizer.encode(_COMMENTARY_COMPLETION),
        "",
        "stop",
    )
    assert parsed_commentary.message["content"] == "Working on it."
    assert parsed_commentary.message["reasoning_content"] == "Plan it."
    assert parsed_commentary.message["recipient"] == "commentary"

    parsed_terminal = renderer.parse_assistant(
        tool_req,
        tokenizer.encode(_TERMINAL_COMPLETION),
        "",
        "stop",
    )
    assert parsed_terminal.output_kind == "reasoning"
    assert parsed_terminal.message["content"] == "Done."
    assert parsed_terminal.message["reasoning_content"] == "Simple."
    assert "recipient" not in parsed_terminal.message


def test_schema_aware_string_args_namespace_tools_and_defer_loading() -> None:
    renderer, tokenizer = _renderer("xhigh")
    tools = [
        {
            "type": "namespace",
            "name": "weather",
            "description": "Weather tools",
            "defer_loading": True,
            "tools": [
                {
                    "type": "function",
                    "defer_loading": None,
                    "function": {
                        "name": "get",
                        "description": "Lookup by zip",
                        "defer_loading": None,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "zip_code": {"type": "string"},
                                "days": {"type": "integer"},
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "alerts",
                        "description": "Active weather alerts",
                        "defer_loading": False,
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
            ],
        },
        {
            "type": "function",
            "function": {
                "name": "slow_lookup",
                "description": "Deferred lookup",
                "defer_loading": True,
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    req = TITOChatRequest(
        messages=({"role": "user", "content": "zip 10001"},),
        tools=tools,
    )
    renderer.render_conversation_tokens(req)
    _messages, kwargs = tokenizer.render_calls[-1]
    assert kwargs["tools"][0]["type"] == "namespace"
    assert "defer_loading" not in kwargs["tools"][0]["tools"][0]["function"]
    assert kwargs["tools"][0]["tools"][1]["function"]["defer_loading"] is False
    assert kwargs["tools"][1]["function"]["defer_loading"] is True

    with pytest.raises(TITOError, match="tool_reference"):
        renderer.render_conversation_tokens(
            TITOChatRequest(
                messages=(
                    {"role": "user", "content": "Find slow_lookup"},
                    {
                        "role": "tool",
                        "name": "tool_search",
                        "content": [{"type": "tool_reference", "name": "slow_lookup"}],
                    },
                ),
                tools=tools,
            )
        )

    completion = (
        " to=self<|message|>Lookup zip.<|eom|>"
        "<|start|>assistant to=weather.get<|message|>"
        '<atem:function_calls>\n<atem:invoke name="weather.get">\n'
        '<atem:parameter name="zip_code">10001</atem:parameter>\n'
        '<atem:parameter name="days">3</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    parsed = renderer.parse_assistant(req, tokenizer.encode(completion), "", "stop")
    assert parsed.output_kind == "tool_calls"
    call = parsed.message["tool_calls"][0]["function"]
    assert call["name"] == "weather.get"
    args = json.loads(call["arguments"])
    assert args == {"zip_code": "10001", "days": 3}
    assert isinstance(args["zip_code"], str)
    assert isinstance(args["days"], int)


@pytest.mark.skipif(
    not os.environ.get("MUSE_GLIMMER_1P5_TOKENIZER_PATH"),
    reason="Set MUSE_GLIMMER_1P5_TOKENIZER_PATH to verify live bundle fingerprint",
)
def test_live_bundle_matches_pinned_fingerprint() -> None:
    # lazy: tokenizer loading requires the optional transformers dependency.
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    path = Path(os.environ["MUSE_GLIMMER_1P5_TOKENIZER_PATH"])
    tok = TokenizersBackend.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    renderer = build_sidecar_tito_renderer(tok, MUSE_GLIMMER_1P5_RENDERER_NAME)
    assert isinstance(renderer, MuseGlimmer1p5TITORenderer)
    req = TITOChatRequest(messages=({"role": "user", "content": "Hello"},))
    assert renderer.stop_sequences(req) == ("<|eot|>",)
    ids = renderer.render_conversation_tokens(req)
    decoded = tok.decode(list(ids), skip_special_tokens=False)
    assert "Meta Superintelligence Labs" in decoded
    assert "Reasoning strength: 512." in decoded
    assert "Current date:" not in decoded
