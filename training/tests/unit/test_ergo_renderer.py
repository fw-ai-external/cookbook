"""Focused regressions for Ergo branches outside the shared scenario bank."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from training.renderer import ToolCall, get_renderer
from training.renderer.errors import RendererError
from training.renderer.model_selection import local_declared_renderer
from training.renderer.verifier.utils.hf_parity import compare_renderer_to_hf, format_divergence
from training.tests.unit.renderer_matrix import _ERGO_REVISION, _ERGO_TOKENIZER
from training.tests.unit.renderer_scenarios import TOOLS
from training.utils.supervised import resolve_renderer_name
from training.utils.tokenizers import load_tokenizer


def _ergo_source() -> tuple[str, str | None]:
    local = os.environ.get("ERGO_TOKENIZER_PATH")
    return (local, None) if local else (_ERGO_TOKENIZER, _ERGO_REVISION)


def test_ergo_model_aliases_and_local_declaration(tmp_path: Path) -> None:
    assert resolve_renderer_name("accounts/fireworks/models/ergo") == "ergo"
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "ergo"}))
    assert local_declared_renderer(str(tmp_path)) == "ergo"
    assert resolve_renderer_name(str(tmp_path)) == "ergo"


@pytest.mark.parametrize("renderer_name", ["ergo", "ergo_disable_thinking"])
@pytest.mark.parametrize("add_generation_prompt", [True, False])
@pytest.mark.parametrize(
    "messages",
    [
        [
            {"role": "system", "content": ""},
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "Sunny."},
        ],
        [
            {"role": "developer", "content": "Be terse."},
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "Sunny."},
        ],
        [
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "Sunny."},
        ],
    ],
)
def test_ergo_tools_preserve_explicit_instruction_turn(
    renderer_name: str,
    add_generation_prompt: bool,
    messages: list[dict],
) -> None:
    model, revision = _ergo_source()
    input_messages = messages[:-1] if add_generation_prompt else messages
    try:
        result = compare_renderer_to_hf(
            renderer_name=renderer_name,
            tokenizer_model=model,
            tokenizer_revision=revision,
            tokenizer_trust_remote_code=False,
            messages=input_messages,
            add_generation_prompt=add_generation_prompt,
            apply_chat_template_kwargs={"enable_thinking": renderer_name == "ergo"},
            tools=TOOLS,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        pytest.skip(f"Ergo tokenizer unavailable: {exc}")
    assert result.match, format_divergence(result)


def test_ergo_invalid_tool_call_json_raises_renderer_error() -> None:
    model, revision = _ergo_source()
    try:
        tokenizer = load_tokenizer(model, revision, False)
    except (OSError, ValueError, RuntimeError) as exc:
        pytest.skip(f"Ergo tokenizer unavailable: {exc}")
    renderer = get_renderer("ergo", tokenizer)
    bad = {
        "role": "assistant",
        "content": "",
        "tool_calls": [ToolCall(function=ToolCall.FunctionBody(name="get_weather", arguments="{bad"))],
    }
    with pytest.raises(RendererError, match="JSON object"):
        renderer.to_openai_message(bad)
