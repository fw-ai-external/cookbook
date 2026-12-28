"""Verify the GLM-5.3, GLM-5.3-Flash, and GLM-5.4 renderer contracts."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import training.renderer.glm5  # noqa: F401 - registers glm53
import transformers
from fireworks.training import sdk
from huggingface_hub import hf_hub_download
from PIL import Image
from training.model_defaults import GLM54_REVISION, GLM54_TOKENIZER
from training.renderer import Renderer, RendererError, get_renderer
from training.renderer.base import TrainOnWhat
from training.renderer.glm5 import Glm53FlashImageTokenCounter, GLM53Renderer
from training.renderer.glm53_flash_effort import GLM53_FLASH_EFFORT_RENDERERS, load_image_token_counter
from training.renderer.glm54 import GLM54_EFFORT_RENDERERS
from training.renderer.plugins import renderer_image_processor_loader
from training.tests.unit.renderer_multimodal_contract import MultimodalRendererContractTests
from training.utils.rl.rollout.renderer import (
    build_multimodal_completions_prompt_token_ids,
)
from training.utils.supervised import (
    build_datum_from_model_input_and_weights,
    build_renderer,
    build_tool_prefixed_messages,
    normalize_messages,
    renderer_supports_images,
    renderer_supports_tool_images,
)
from training.utils.tokenizers import load_tokenizer

_TOKENIZER = "zai-org/GLM-5.3"
_TOKENIZER_REVISION = "935644c05e76fc198714f4cca449fd8b970ff6d7"
_FLASH_TOKENIZER = "zai-org/GLM-5.3-Flash"
_FLASH_TOKENIZER_REVISION = "690b705278a3a58e538fcb37c2ca8b5f9511213c"
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Get weather",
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
            "name": "time",
            "description": "Get time",
            "parameters": {
                "type": "object",
                "properties": {"zone": {"type": "string"}},
                "required": ["zone"],
            },
        },
    },
]


def _load_tokenizer(
    model_name: str,
    revision: str,
    *,
    path_env: str,
) -> transformers.PreTrainedTokenizerBase | None:
    tokenizer_source = os.environ.get(path_env, model_name)
    try:
        return transformers.AutoTokenizer.from_pretrained(
            tokenizer_source,
            revision=revision if tokenizer_source == model_name else None,
            trust_remote_code=True,
        )
    except Exception:  # noqa: BLE001 - network/auth/cache availability
        return None


@pytest.fixture(scope="module")
def tokenizer():
    tok = _load_tokenizer(
        _TOKENIZER,
        _TOKENIZER_REVISION,
        path_env="GLM53_TOKENIZER_PATH",
    )
    if tok is None:
        pytest.skip(f"GLM-5.3 tokenizer not available: " f"{_TOKENIZER!r}@{_TOKENIZER_REVISION}")
    if not getattr(tok, "chat_template", None):
        pytest.skip("Loaded GLM-5.3 tokenizer has no chat template.")
    return tok


@pytest.fixture(scope="module")
def flash_tokenizer():
    tok = _load_tokenizer(
        _FLASH_TOKENIZER,
        _FLASH_TOKENIZER_REVISION,
        path_env="GLM53_FLASH_TOKENIZER_PATH",
    )
    if tok is None:
        pytest.skip(f"GLM-5.3-Flash tokenizer not available: " f"{_FLASH_TOKENIZER!r}@{_FLASH_TOKENIZER_REVISION}")
    if not getattr(tok, "chat_template", None):
        pytest.skip("Loaded GLM-5.3-Flash tokenizer has no chat template.")
    return tok


@pytest.fixture(scope="module")
def renderer(tokenizer):
    return get_renderer("glm53", tokenizer)


@pytest.fixture(scope="module")
def flash_renderer(flash_tokenizer: Any) -> Any:
    return get_renderer("glm53_flash", flash_tokenizer)


@pytest.fixture(scope="module", params=["glm53_flash", "glm54"])
def image_renderer(request: pytest.FixtureRequest) -> tuple[Any, Renderer]:
    if request.param == "glm54":
        override = os.environ.get("GLM54_TOKENIZER_PATH")
        try:
            if override:
                source = override
                tokenizer = load_tokenizer(override, trust_remote_code=False)
            else:
                config = hf_hub_download(GLM54_TOKENIZER, "processor_config.json", revision=GLM54_REVISION)
                source = str(Path(config).parent)
                tokenizer = load_tokenizer(GLM54_TOKENIZER, GLM54_REVISION, trust_remote_code=False)
        except Exception:  # noqa: BLE001 - network/auth/cache availability
            pytest.skip(f"GLM-5.4 tokenizer or processor config not available: {GLM54_TOKENIZER!r}@{GLM54_REVISION}")
        renderer = build_renderer(tokenizer, source, "glm54_preserve_thinking")
        return tokenizer, renderer

    tokenizer = request.getfixturevalue("flash_tokenizer")
    return tokenizer, get_renderer(
        "glm53_flash",
        tokenizer,
        image_processor=Glm53FlashImageTokenCounter(),
    )


def _hf_tokens(
    tokenizer,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    tools: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> list[int]:
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        **kwargs,
    )
    return list(tokenizer.encode(text, add_special_tokens=False))


def _generation_tokens(
    renderer,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
) -> list[int]:
    normalized = build_tool_prefixed_messages(
        messages,
        renderer=renderer,
        tools=tools,
    )
    return list(renderer.build_generation_prompt(normalized).to_ints())


def _generation_input(
    renderer: Any,
    messages: list[dict[str, Any]],
) -> sdk.ModelInput:
    return renderer.build_generation_prompt(normalize_messages(messages))


def _expand_image_chunks(
    tokenizer: Any,
    model_input: sdk.ModelInput,
) -> list[int]:
    image = tokenizer.convert_tokens_to_ids("<|image|>")
    expanded: list[int] = []
    for chunk in model_input.chunks:
        if isinstance(chunk, sdk.types.EncodedTextChunk):
            expanded.extend(int(token) for token in chunk.tokens)
        elif isinstance(chunk, sdk.types.ImageChunk):
            expanded.extend([image] * int(chunk.expected_tokens))
        else:  # pragma: no cover - renderer emits only these two chunk types
            raise TypeError(type(chunk))
    return expanded


def _expand_hf_image_tokens(
    tokenizer: Any,
    tokens: list[int],
    expected_tokens: list[int],
) -> list[int]:
    image = tokenizer.convert_tokens_to_ids("<|image|>")
    expanded: list[int] = []
    image_index = 0
    for token in tokens:
        if token == image:
            assert image_index < len(expected_tokens)
            expanded.extend([image] * expected_tokens[image_index])
            image_index += 1
        else:
            expanded.append(token)
    assert image_index == len(expected_tokens)
    return expanded


def _supervised_tokens(renderer, messages: list[dict[str, Any]]) -> list[int]:
    model_input, _ = renderer.build_supervised_example(normalize_messages(messages))
    return list(model_input.to_ints())


def _without_terminal_role_stop(tokenizer, tokens: list[int]) -> list[int]:
    user = tokenizer.encode("<|user|>", add_special_tokens=False)
    assert len(user) == 1
    assert tokens[-1] == user[0]
    return tokens[:-1]


def _parallel_tool_messages(
    results: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "weather and time"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_weather",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": {"city": "Paris"},
                    },
                },
                {
                    "id": "call_time",
                    "type": "function",
                    "function": {
                        "name": "time",
                        "arguments": {"zone": "UTC"},
                    },
                },
            ],
        },
        *[{"role": "tool", "tool_call_id": tool_call_id, "content": content} for tool_call_id, content in results],
    ]


def test_registered_glm53_renderer(tokenizer, renderer):
    assert type(renderer).__name__ == "GLM53Renderer"
    assert renderer.has_extension_property is True


def test_registered_glm53_flash_renderer(flash_tokenizer, flash_renderer):
    assert type(flash_renderer).__name__ == "GLM53FlashRenderer"
    assert flash_renderer.has_extension_property is True
    assert flash_renderer.image_placeholder_token_id == int(flash_tokenizer.convert_tokens_to_ids("<|image|>"))
    assert flash_renderer._begin_of_image_token_id == int(flash_tokenizer.convert_tokens_to_ids("<|begin_of_image|>"))
    assert flash_renderer._end_of_image_token_id == int(flash_tokenizer.convert_tokens_to_ids("<|end_of_image|>"))


def test_glm_token_in_rl_uses_native_image_placeholder(
    image_renderer: tuple[Any, Renderer],
) -> None:
    tokenizer, renderer = image_renderer
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "inspect "},
                {"type": "image", "image": Image.new("RGB", (32, 32))},
            ],
        }
    ]
    model_input = renderer.build_generation_prompt(normalize_messages(messages))
    prompt_token_ids, images = build_multimodal_completions_prompt_token_ids(
        messages,
        model_input,
        tokenizer,
        renderer=renderer,
    )

    placeholder_id = int(tokenizer.convert_tokens_to_ids("<|image|>"))
    assert prompt_token_ids.count(placeholder_id) == 1
    image_pos = prompt_token_ids.index(placeholder_id)
    assert prompt_token_ids[image_pos - 1] == int(tokenizer.convert_tokens_to_ids("<|begin_of_image|>"))
    assert prompt_token_ids[image_pos + 1] == int(tokenizer.convert_tokens_to_ids("<|end_of_image|>"))
    assert prompt_token_ids == _hf_tokens(
        tokenizer,
        messages,
        add_generation_prompt=True,
    )
    assert len(images) == 1


def test_flash_and_text_only_templates_share_text_wire_contract(
    tokenizer: Any,
    flash_tokenizer: Any,
) -> None:
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "weather and time"},
        {
            "role": "assistant",
            "reasoning_content": "I should call both tools.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_weather",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": {"city": "Paris"},
                    },
                },
                {
                    "id": "call_time",
                    "type": "function",
                    "function": {"name": "time", "arguments": {"zone": "UTC"}},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_time", "content": "12:00"},
        {"role": "tool", "tool_call_id": "call_weather", "content": "sunny"},
    ]
    assert _hf_tokens(
        tokenizer,
        messages,
        add_generation_prompt=True,
        tools=_TOOLS,
    ) == _hf_tokens(
        flash_tokenizer,
        messages,
        add_generation_prompt=True,
        tools=_TOOLS,
    )


def test_flash_and_text_only_templates_intentionally_diverge_for_images(
    tokenizer: Any,
    flash_tokenizer: Any,
) -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "inspect "},
                {"type": "image", "image": "unused-by-template"},
            ],
        }
    ]
    text_only = tokenizer.apply_chat_template(messages, tokenize=False)
    flash = flash_tokenizer.apply_chat_template(messages, tokenize=False)
    assert "unable to process this image" in text_only
    assert "<|begin_of_image|><|image|><|end_of_image|>" in flash


@pytest.mark.parametrize(
    ("height", "width", "expected_patches", "expected_tokens"),
    [
        (14, 14, 64, 16),
        (64, 128, 72, 18),
        (224, 224, 256, 64),
        (720, 1280, 4784, 1196),
        (10_000, 10_000, 31_684, 7921),
    ],
)
def test_image_token_counter_matches_hf_geometry(
    height: int,
    width: int,
    expected_patches: int,
    expected_tokens: int,
) -> None:
    counter = Glm53FlashImageTokenCounter()
    patches = counter.get_number_of_image_patches(height, width)
    assert patches == expected_patches
    assert patches // counter.merge_size**2 == expected_tokens


def test_image_token_counter_loads_nested_processor_config(tmp_path: Any) -> None:
    processor_config = {
        "image_processor": {
            "image_processor_type": "Glm5NextImageProcessor",
            "patch_size": 7,
            "temporal_patch_size": 2,
            "merge_size": 4,
            "min_image_tokens": 8,
            "max_image_tokens": 512,
        },
        "processor_class": "Glm5NextProcessor",
    }
    (tmp_path / "processor_config.json").write_text(
        json.dumps(processor_config),
        encoding="utf-8",
    )
    counter = Glm53FlashImageTokenCounter.from_pretrained(str(tmp_path))
    assert counter.patch_size == 7
    assert counter.temporal_patch_size == 2
    assert counter.merge_size == 4
    assert counter.min_image_tokens == 8
    assert counter.max_image_tokens == 512


def test_generation_prompt_preserves_interleaved_images_with_hf_parity(
    image_renderer: tuple[Any, Renderer],
) -> None:
    tokenizer, renderer = image_renderer
    first = Image.new("RGB", (224, 224), "red")
    second = Image.new("RGB", (128, 64), "blue")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "first="},
                {"type": "image", "image": first},
                {"type": "text", "text": ";second="},
                {"type": "image", "image": second},
                {"type": "text", "text": ";compare"},
            ],
        }
    ]

    model_input = _generation_input(renderer, messages)
    image_chunks = [chunk for chunk in model_input.chunks if isinstance(chunk, sdk.types.ImageChunk)]
    assert [chunk.expected_tokens for chunk in image_chunks] == [64, 18]
    assert _expand_image_chunks(tokenizer, model_input) == _expand_hf_image_tokens(
        tokenizer,
        _hf_tokens(tokenizer, messages, add_generation_prompt=True),
        [64, 18],
    )


def test_tool_image_preserves_hf_wrapper_and_is_context_only(
    image_renderer: tuple[Any, Renderer],
) -> None:
    tokenizer, renderer = image_renderer
    image = Image.new("RGB", (224, 224), "green")
    messages = [
        {"role": "user", "content": "inspect"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_capture",
                    "type": "function",
                    "function": {"name": "capture", "arguments": {}},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_capture",
            "content": [
                {"type": "text", "text": "before"},
                {"type": "image", "image": image},
                {"type": "text", "text": "after"},
            ],
        },
        {"role": "assistant", "content": "done"},
    ]

    model_input, weights = renderer.build_supervised_example(
        normalize_messages(messages),
        train_on_what=TrainOnWhat.ALL_TOKENS,
    )
    image_chunks = [chunk for chunk in model_input.chunks if isinstance(chunk, sdk.types.ImageChunk)]
    assert [chunk.expected_tokens for chunk in image_chunks] == [64]

    cursor = 0
    for chunk in model_input.chunks:
        chunk_weights = weights[cursor : cursor + chunk.length]
        if isinstance(chunk, sdk.types.ImageChunk):
            assert chunk_weights.eq(0).all()
        cursor += chunk.length
    assert cursor == len(weights)

    ours = _expand_image_chunks(tokenizer, model_input)
    assert ours[-1] == tokenizer.convert_tokens_to_ids("<|user|>")
    assert ours[:-1] == _expand_hf_image_tokens(
        tokenizer,
        _hf_tokens(tokenizer, messages, add_generation_prompt=False),
        [64],
    )
    datum = build_datum_from_model_input_and_weights(model_input, weights.tolist()).datum
    target_tokens = datum.loss_fn_inputs["target_tokens"].data
    assert len(target_tokens) == datum.model_input.length == len(ours) - 1
    image_target_start = ours.index(tokenizer.convert_tokens_to_ids("<|image|>")) - 1
    assert target_tokens[image_target_start : image_target_start + 64] == [0] * 64


def test_image_content_requires_processor(
    flash_renderer: Any,
) -> None:
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": Image.new("RGB", (32, 32))}],
        }
    ]
    with pytest.raises(RendererError, match="requires an image processor"):
        _generation_input(flash_renderer, messages)


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "hello"}],
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "<think>old</think>a1"},
            {"role": "user", "content": "q2"},
        ],
    ],
)
def test_generation_prompt_matches_hf(tokenizer, renderer, messages):
    assert _generation_tokens(renderer, messages) == _hf_tokens(
        tokenizer,
        messages,
        add_generation_prompt=True,
    )


def test_enable_thinking_false_is_ignored_like_hf(tokenizer, renderer):
    messages = [{"role": "user", "content": "hello"}]
    assert _generation_tokens(renderer, messages) == _hf_tokens(
        tokenizer,
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def test_default_preserves_historical_reasoning(tokenizer, renderer):
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "<think>old</think>a1"},
        {"role": "user", "content": "q2"},
    ]
    decoded = tokenizer.decode(_generation_tokens(renderer, messages))
    assert "<think>old</think>a1" in decoded


def test_supervised_example_matches_hf_modulo_training_stop(tokenizer, renderer):
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "reasoning_content": "work", "content": "a1"},
    ]
    ours = _without_terminal_role_stop(
        tokenizer,
        _supervised_tokens(renderer, messages),
    )
    assert ours == _hf_tokens(
        tokenizer,
        messages,
        add_generation_prompt=False,
    )


@pytest.mark.parametrize(
    ("tool_calls", "expected_stop"),
    [
        (None, "<|user|>"),
        (
            [
                {
                    "id": "call_weather",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": {"city": "Paris"},
                    },
                }
            ],
            "<|observation|>",
        ),
    ],
)
def test_flash_supervised_stop_uses_posttraining_role_sentinel_not_eot(
    flash_tokenizer: Any,
    flash_renderer: Any,
    tool_calls: list[dict[str, Any]] | None,
    expected_stop: str,
) -> None:
    assistant: dict[str, Any] = {
        "role": "assistant",
        "reasoning_content": "work",
        "content": "answer",
    }
    if tool_calls is not None:
        assistant["tool_calls"] = tool_calls
    messages = [{"role": "user", "content": "question"}, assistant]

    model_input, weights = flash_renderer.build_supervised_example(normalize_messages(messages))
    ours = list(model_input.to_ints())
    expected_stop_id = flash_tokenizer.convert_tokens_to_ids(expected_stop)
    eot_id = flash_tokenizer.convert_tokens_to_ids("<|endoftext|>")

    assert ours[-1] == expected_stop_id
    assert int(weights[-1]) == 1
    assert eot_id not in ours
    assert ours[:-1] == _hf_tokens(
        flash_tokenizer,
        messages,
        add_generation_prompt=False,
    )


def test_parallel_tool_results_follow_call_order(tokenizer, renderer):
    messages = _parallel_tool_messages([("call_time", "12:00"), ("call_weather", "sunny")])
    ours = _generation_tokens(renderer, messages, tools=_TOOLS)
    assert ours == _hf_tokens(
        tokenizer,
        messages,
        add_generation_prompt=True,
        tools=_TOOLS,
    )
    rendered = tokenizer.decode(ours)
    assert rendered.index("sunny") < rendered.index("12:00")


def test_duplicate_tool_result_ids_fall_back_to_source_order(tokenizer, renderer):
    messages = _parallel_tool_messages([("call_time", "first"), ("call_time", "second")])
    ours = _generation_tokens(renderer, messages, tools=_TOOLS)
    assert ours == _hf_tokens(
        tokenizer,
        messages,
        add_generation_prompt=True,
        tools=_TOOLS,
    )
    rendered = tokenizer.decode(ours)
    assert rendered.index("first") < rendered.index("second")


def test_flash_invalid_tool_result_block_matches_current_hf(
    flash_tokenizer: Any,
    flash_renderer: Any,
) -> None:
    messages = _parallel_tool_messages([("call_time", "first"), ("call_time", "second")])
    ours = _generation_tokens(flash_renderer, messages, tools=_TOOLS)

    assert ours == _hf_tokens(
        flash_tokenizer,
        messages,
        add_generation_prompt=True,
        tools=_TOOLS,
    )
    rendered = flash_tokenizer.decode(ours)
    assert rendered.index("first") < rendered.index("second")


def test_reasoning_effort_overrides_initial_prompt_line(tokenizer):
    messages = [{"role": "user", "content": "hi"}]

    default = GLM53Renderer(tokenizer)
    assert default._initial_prompt_text == "<|system|>Reasoning Effort: Max"
    assert "Reasoning Effort: Max" in tokenizer.decode(default.build_generation_prompt(list(messages)).to_ints())

    low = GLM53Renderer(tokenizer, reasoning_effort="low")
    rendered = tokenizer.decode(low.build_generation_prompt(list(messages)).to_ints())
    assert "Reasoning Effort: Low" in rendered
    assert "Max" not in rendered.split("Reasoning Effort:")[1].split("\n")[0]

    # medium/high fold into the template's High tier, mirroring the serving
    # conversation-style mapping.
    high = GLM53Renderer(tokenizer, reasoning_effort="medium")
    assert "Reasoning Effort: High" in tokenizer.decode(high.build_generation_prompt(list(messages)).to_ints())

    max_effort = GLM53Renderer(tokenizer, reasoning_effort="max")
    assert (
        max_effort.build_generation_prompt(list(messages)).to_ints()
        == default.build_generation_prompt(list(messages)).to_ints()
    )


def test_reasoning_effort_rejects_unknown_tier(tokenizer):
    with pytest.raises(ValueError, match="unknown reasoning_effort"):
        GLM53Renderer(tokenizer, reasoning_effort="ultra")


@pytest.mark.parametrize(("effort", "tier"), [("low", "Low"), ("high", "High"), ("max", "Max")])
def test_effort_pinned_flash_names_match_hf_and_survive_pickle(flash_tokenizer: Any, effort: str, tier: str) -> None:
    messages = [
        {"role": "system", "content": "Put the final answer in \\boxed{}."},
        {"role": "user", "content": "What is 2 + 3?"},
    ]
    renderer = get_renderer(f"glm53_flash_{effort}", flash_tokenizer)
    ours = _generation_tokens(renderer, messages)
    assert ours == _hf_tokens(flash_tokenizer, messages, add_generation_prompt=True, reasoning_effort=effort)
    assert f"<|system|>Reasoning Effort: {tier}" in flash_tokenizer.decode(ours)

    # Pickling rebuilds a renderer from its registered name, so the effort must
    # live in the name rather than in a constructor argument. Restore reloads
    # the tokenizer by name without the fixture's pinned revision, so compare
    # the effort line rather than token IDs.
    restored = pickle.loads(pickle.dumps(renderer))
    assert restored._renderer_name == f"glm53_flash_{effort}"
    assert restored._initial_prompt_text == f"<|system|>Reasoning Effort: {tier}"


@pytest.mark.parametrize("name", (*GLM53_FLASH_EFFORT_RENDERERS, "glm54", "glm54_preserve_thinking", "glm54_interleaved", *GLM54_EFFORT_RENDERERS))
def test_glm_names_register_the_flash_image_loader(name: str) -> None:
    # Supervised builds and pickle restore both consult this loader.
    assert renderer_image_processor_loader(name) is load_image_token_counter
    assert renderer_supports_images(name)
    assert renderer_supports_tool_images(name)


@pytest.mark.parametrize(("effort", "tier"), [("low", "Low"), ("high", "High"), ("max", "Max")])
def test_effort_pinned_glm54_names_match_hf_and_survive_pickle(effort: str, tier: str) -> None:
    tokenizer = _load_tokenizer(GLM54_TOKENIZER, GLM54_REVISION, path_env="GLM54_TOKENIZER_PATH")
    if tokenizer is None:
        pytest.skip(f"GLM-5.4 tokenizer not available: {GLM54_TOKENIZER!r}@{GLM54_REVISION}")
    messages = [
        {"role": "system", "content": "Put the final answer in \\boxed{}."},
        {"role": "user", "content": "What is 2 + 3?"},
    ]
    renderer = get_renderer(f"glm54_{effort}", tokenizer)
    ours = _generation_tokens(renderer, messages)
    assert ours == _hf_tokens(tokenizer, messages, add_generation_prompt=True, reasoning_effort=effort)
    assert f"<|system|>Reasoning Effort: {tier}" in tokenizer.decode(ours)

    restored = pickle.loads(pickle.dumps(renderer))
    assert restored._renderer_name == f"glm54_{effort}"
    assert restored._initial_prompt_text == f"<|system|>Reasoning Effort: {tier}"
    if effort == "max":
        assert ours == _generation_tokens(get_renderer("glm54", tokenizer), messages)


def test_effort_name_restores_its_image_processor_through_the_loader(flash_tokenizer: Any, monkeypatch: Any) -> None:
    counter = Glm53FlashImageTokenCounter(patch_size=14)
    loaded: list[str] = []

    def fake_from_pretrained(model_name: str) -> Glm53FlashImageTokenCounter:
        loaded.append(model_name)
        return counter

    monkeypatch.setattr(Glm53FlashImageTokenCounter, "from_pretrained", fake_from_pretrained)
    renderer = get_renderer("glm53_flash_low", flash_tokenizer, image_processor=counter, model_name=_FLASH_TOKENIZER)
    restored = pickle.loads(pickle.dumps(renderer))
    assert loaded == [_FLASH_TOKENIZER]
    assert restored.image_processor is counter


def test_flash_max_name_matches_the_default(flash_tokenizer: Any, flash_renderer: Any) -> None:
    messages = [{"role": "user", "content": "hi"}]
    pinned = get_renderer("glm53_flash_max", flash_tokenizer)
    assert _generation_tokens(pinned, messages) == _generation_tokens(flash_renderer, messages)


class TestGlm53FlashMultimodalContracts(MultimodalRendererContractTests):
    cases = [
        SimpleNamespace(
            renderer="glm53_flash",
            model=_FLASH_TOKENIZER,
            revision=_FLASH_TOKENIZER_REVISION,
            path_env="GLM53_FLASH_TOKENIZER_PATH",
        ),
        SimpleNamespace(
            renderer="glm54",
            model=GLM54_TOKENIZER,
            revision=GLM54_REVISION,
            path_env="GLM54_TOKENIZER_PATH",
        ),
    ]
    image_fixtures = [((224, 224), 64), ((128, 64), 18), ((14, 14), 16)]

    def load_image_renderer(self, case):
        tokenizer = _load_tokenizer(case.model, case.revision, path_env=case.path_env)
        try:
            config, _ = transformers.PretrainedConfig.get_config_dict(
                case.model, revision=case.revision
            )
        except OSError:
            tokenizer = None
        if tokenizer is None:
            pytest.skip(f"{case.model} tokenizer or config not available")
        renderer = get_renderer(case.renderer, tokenizer, image_processor=Glm53FlashImageTokenCounter())
        # FireTitan synthesizes no BOI/EOI when the renderer writes the checkpoint's own boundary IDs.
        boundaries = (renderer._begin_of_image_token_id, renderer._end_of_image_token_id)
        assert boundaries == (config["image_start_token_id"], config["image_end_token_id"])
        return tokenizer, renderer, config["image_token_id"]
