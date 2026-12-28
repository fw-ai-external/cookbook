"""Unit tests for the Muse Glimmer 1.5 (30B) ATEM training renderer."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import pytest
from PIL import Image

from fireworks.training import sdk
from training.model_defaults import TOKENIZER_MODELS
from training.renderer import (
    Message,
    ParseTermination,
    RendererError,
    TrainOnWhat,
    get_renderer,
)
from training.renderer.base import ToolCall, ToolSpec
from training.renderer.model_selection import resolve_exact_model_renderer
from training.renderer.muse_glimmer import MuseGlimmerImageTokenCounter
from training.renderer import muse_glimmer_1p5 as muse_glimmer_1p5_mod
from training.renderer.muse_glimmer_1p5 import (
    MuseGlimmer1p5Options,
    MuseGlimmer1p5Renderer,
)
from training.renderer.plugins import (
    renderer_plugin_supports_images,
    renderer_plugin_supports_tool_images,
)
from training.tokenizer_identity import (
    is_standard_tokenizer_model_name,
    is_standard_tokenizer_renderer_name,
)
from training.utils.supervised import build_tool_prefixed_messages, normalize_messages


class _Glimmer1p5StubTokenizer:
    """Minimal reversible tokenizer mirroring Muse Glimmer 1.5 special tokens."""

    bos_token = "<|begin_of_text|>"
    eos_token = "<|eot|>"
    eos_token_id = 200008
    name_or_path = "meta-models/Muse-Glimmer-1.5-30B"
    _specials = {
        "<|begin_of_text|>": 200000,
        "<|start|>": 200006,
        "<|message|>": 200023,
        "<|eom|>": 200007,
        "<|eot|>": 200008,
        "<|patch|>": 200092,
    }
    _id_to_special = {token_id: text for text, token_id in _specials.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        out: list[int] = []
        i = 0
        while i < len(text):
            for token_str, token_id in self._specials.items():
                if text.startswith(token_str, i):
                    out.append(token_id)
                    i += len(token_str)
                    break
            else:
                out.append(1000 + ord(text[i]))
                i += 1
        return out

    def decode(self, tokens: list[int], **_kwargs) -> str:
        return "".join(
            self._id_to_special[t] if t in self._id_to_special else chr(t - 1000)
            for t in tokens
        )


def _decode_model_input(tokenizer: _Glimmer1p5StubTokenizer, model_input: sdk.types.ModelInput) -> str:
    parts: list[str] = []
    for chunk in model_input.chunks:
        if isinstance(chunk, sdk.types.EncodedTextChunk):
            parts.append(tokenizer.decode(list(chunk.tokens)))
        elif isinstance(chunk, sdk.types.ImageChunk):
            parts.append(f"<IMAGE:{chunk.expected_tokens}>")
    return "".join(parts)


def test_model_selection_and_standard_tokenizer_policy() -> None:
    assert resolve_exact_model_renderer("meta-models/Muse-Glimmer-1.5-30B") == "muse_glimmer_1p5"
    assert resolve_exact_model_renderer("accounts/fireworks/models/muse-glimmer-1p5-30b") == "muse_glimmer_1p5"
    assert (
        TOKENIZER_MODELS["accounts/fireworks/models/muse-glimmer-1p5-30b"]
        == "meta-models/Muse-Glimmer-1.5-30B"
    )
    assert is_standard_tokenizer_model_name("meta-models/Muse-Glimmer-1.5-30B")
    assert is_standard_tokenizer_model_name("accounts/fireworks/models/muse-glimmer-1p5-30b")
    for name in (
        "muse_glimmer_1p5",
        "muse_glimmer_1p5_low",
        "muse_glimmer_1p5_medium",
        "muse_glimmer_1p5_high",
        "muse_glimmer_1p5_xhigh",
    ):
        assert is_standard_tokenizer_renderer_name(name)


def test_effort_registrations_and_system_preamble(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FrozenDate(date):
        @classmethod
        def today(cls) -> date:
            return cls(2026, 3, 1)

    monkeypatch.setattr(muse_glimmer_1p5_mod, "date", _FrozenDate)
    tok = _Glimmer1p5StubTokenizer()
    for name, expected_budget in (
        ("muse_glimmer_1p5", 512),
        ("muse_glimmer_1p5_low", 8),
        ("muse_glimmer_1p5_medium", 32),
        ("muse_glimmer_1p5_high", 256),
        ("muse_glimmer_1p5_xhigh", 512),
    ):
        assert renderer_plugin_supports_images(name) is True
        assert renderer_plugin_supports_tool_images(name) is True
        renderer = get_renderer(name, tok)
        assert isinstance(renderer, MuseGlimmer1p5Renderer)
        rendered = _decode_model_input(
            tok,
            renderer.build_generation_prompt([Message(role="user", content="hello")]),
        )
        assert rendered.startswith("<|begin_of_text|><|start|>system<|message|>")
        assert (
            "You are an open source large language model trained by Meta Superintelligence Labs"
            in rendered
        )
        assert "Knowledge cutoff: 2026-02-28." in rendered
        assert "Current date: 2026-03-01." in rendered
        assert f"Reasoning strength: {expected_budget}." in rendered
        assert rendered.endswith("<|start|>user<|message|>hello<|eot|><|start|>assistant")


def test_escape_does_not_mangle_audio_and_escapes_control_tokens() -> None:
    tok = _Glimmer1p5StubTokenizer()
    renderer = MuseGlimmer1p5Renderer(
        tok, options=MuseGlimmer1p5Options(include_current_date=False)
    )
    rendered = _decode_model_input(
        tok,
        renderer.build_generation_prompt(
            [Message(role="user", content="keep <audio> break <|eot|> <image> <video>")]
        ),
    )
    assert "keep <audio> break < |eot|> < image> < video>" in rendered


def test_tool_defs_additional_properties_and_constraints_and_commentary() -> None:
    tok = _Glimmer1p5StubTokenizer()
    renderer = MuseGlimmer1p5Renderer(
        tok, options=MuseGlimmer1p5Options(include_current_date=False)
    )
    tools: list[ToolSpec] = [
        {
            "name": "get_weather",
            "description": "Lookup weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        {
            "name": "ping",
            "description": "Ping service",
            "parameters": {},
        },
    ]
    messages = renderer.create_conversation_prefix_with_tools(tools, "Be concise.") + [
        Message(role="user", content="Weather in Paris?"),
        Message(
            role="assistant",
            content="Checking weather now.",
            reasoning_content="Need get_weather.",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCall.FunctionBody(
                        name="get_weather",
                        arguments=json.dumps({"city": "Paris"}),
                    ),
                )
            ],
        ),
        Message(role="tool", tool_call_id="call_1", content='{"temp": 20}'),
        Message(
            role="assistant",
            reasoning_content="20C in Paris.",
            content="It is 20C in Paris.",
        ),
    ]
    model_input, _weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
    )
    rendered = _decode_model_input(tok, model_input)
    assert 'like the following:\n<atem:function_calls>' in rendered
    assert "as part of your reply to the user" not in rendered
    assert '"additionalProperties": false' in rendered
    assert (
        '{"name": "ping", "description": "Ping service", "parameters": '
        '{"type": "object", "properties": {}, "additionalProperties": false}}'
    ) in rendered
    assert "Tool Use Constraints:" in rendered
    assert "<|start|>assistant to=commentary<|message|>Checking weather now.<|eom|>" in rendered
    assert "<|start|>tool get_weather<|message|>" in rendered


def test_image_chunk_uses_glimmer_counter_without_wrapper_tokens() -> None:
    tok = _Glimmer1p5StubTokenizer()
    counter = MuseGlimmerImageTokenCounter(patch_size=14, merge_size=2, max_image_tokens=4096)
    renderer = MuseGlimmer1p5Renderer(
        tok,
        image_processor=counter,
        options=MuseGlimmer1p5Options(include_current_date=False),
    )
    img = Image.new("RGB", (280, 280), color=(10, 20, 30))
    model_input = renderer.build_generation_prompt(
        [
            Message(
                role="user",
                content=[
                    {"type": "image", "image": img},
                    {"type": "text", "text": "describe"},
                ],
            )
        ]
    )
    rendered = _decode_model_input(tok, model_input)
    assert "<|start|>user<|message|><IMAGE:100>describe<|eot|>" in rendered
    assert "<|image_start|>" not in rendered


def test_parse_response_commentary_and_tool_call() -> None:
    tok = _Glimmer1p5StubTokenizer()
    renderer = get_renderer("muse_glimmer_1p5", tok)
    completion = (
        " to=self<|message|>Plan.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking.<|eom|>"
        "<|start|>assistant to=get_weather<|message|>"
        '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Tokyo</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    parsed, termination = renderer.parse_response(tok.encode(completion))
    assert termination is ParseTermination.STOP_SEQUENCE
    assert parsed["tool_calls"][0].function.name == "get_weather"
    assert json.loads(parsed["tool_calls"][0].function.arguments) == {"city": "Tokyo"}
    openai_msg = renderer.to_openai_message(parsed)
    assert openai_msg["reasoning_content"] == "Plan."
    assert openai_msg["content"] == "Checking."


def test_invalid_deferred_render_mode_raises() -> None:
    with pytest.raises(ValueError, match="deferred_render_mode"):
        MuseGlimmer1p5Options(deferred_render_mode="bogus")


def test_reserved_tool_name_rejected() -> None:
    tok = _Glimmer1p5StubTokenizer()
    renderer = get_renderer("muse_glimmer_1p5", tok)
    with pytest.raises(RendererError, match="conflicts with a reserved message recipient"):
        renderer.create_conversation_prefix_with_tools(
            [{"name": "commentary", "description": "bad", "parameters": {}}]
        )


def test_structured_thinking_and_namespace_tools_through_supervised_pipeline() -> None:
    tok = _Glimmer1p5StubTokenizer()
    renderer = MuseGlimmer1p5Renderer(
        tok, options=MuseGlimmer1p5Options(include_current_date=False)
    )
    normalized = normalize_messages(
        [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "thinking": "Add 2 and 2.", "content": "4"},
        ]
    )
    rendered = _decode_model_input(
        tok,
        renderer.build_supervised_example(
            normalized, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
        )[0],
    )
    assert "<|start|>assistant to=self<|message|>Add 2 and 2.<|eom|>" in rendered
    assert "<|start|>assistant to=user<|message|>4<|eot|>" in rendered

    parsed, _ = renderer.parse_response(
        tok.encode(" to=self<|message|>Roundtrip.<|eom|><|start|>assistant to=user<|message|>OK<|eot|>")
    )
    roundtrip = _decode_model_input(
        tok,
        renderer.build_generation_prompt([Message(role="user", content="hi"), parsed]),
    )
    assert "<|start|>assistant to=self<|message|>Roundtrip.<|eom|>" in roundtrip
    assert "<|start|>assistant to=user<|message|>OK<|eot|>" in roundtrip

    ns_tools = [
        {
            "type": "namespace",
            "name": "weather",
            "description": "Weather tools",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get",
                        "description": "Get forecast",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                }
            ],
        }
    ]
    assembled = build_tool_prefixed_messages(
        [{"role": "user", "content": "Paris?"}],
        renderer=renderer,
        tools=ns_tools,
    )
    ns_rendered = _decode_model_input(tok, renderer.build_generation_prompt(assembled))
    assert '"name": "weather.get"' in ns_rendered
    assert '"weather.*"' in ns_rendered


@pytest.mark.skipif(
    not os.environ.get("MUSE_GLIMMER_1P5_TOKENIZER_PATH"),
    reason="Set MUSE_GLIMMER_1P5_TOKENIZER_PATH to run live HF chat_template.jinja parity",
)
def test_real_hf_chat_template_exact_parity() -> None:
    # lazy: tokenizer loading requires the optional transformers dependency.
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    path = Path(os.environ["MUSE_GLIMMER_1P5_TOKENIZER_PATH"])
    tok = TokenizersBackend.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Lookup weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Ping",
                "parameters": {},
            },
        },
    ]
    conversation = [
        {"role": "system", "content": "Follow reasoning effort instructions."},
        {"role": "user", "content": "Check Paris weather and keep <audio> intact."},
        {
            "role": "assistant",
            "reasoning_content": "Calling get_weather.",
            "content": "Looking it up.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 20}'},
        {"role": "assistant", "reasoning_content": "Done.", "content": "It is 20C."},
        {"role": "user", "content": "Thanks!"},
    ]
    for effort in ("low", "medium", "high", "xhigh"):
        expected = tok.apply_chat_template(
            conversation,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
            current_date="2026-03-01",
        )
        renderer = MuseGlimmer1p5Renderer(
            tok,
            options=MuseGlimmer1p5Options(
                reasoning_effort=effort,
                current_date="2026-03-01",
            ),
        )
        renderer_messages = renderer.create_conversation_prefix_with_tools(
            [t["function"] for t in tools],
            "Follow reasoning effort instructions.",
        ) + [Message(**m) for m in conversation[1:]]
        model_input = renderer.build_generation_prompt(renderer_messages)
        actual = tok.decode(list(model_input.to_ints()), skip_special_tokens=False)
        assert actual == expected
        expected_ids = tok.encode(expected, add_special_tokens=False)
        assert list(model_input.to_ints()) == expected_ids
