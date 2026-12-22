"""Regression coverage for the default Qwen4 text RL path."""

import asyncio
import json
import os
from types import SimpleNamespace

import pytest
from fireworks.training.sdk.sampling import SampledCompletion

from training.model_defaults import QWEN4_REVISION, QWEN4_TOKENIZER
from training.recipes.rl_loop import single_turn_rollout_fn
from training.renderer._tokenizer_utils import _get_hf_tokenizer
from training.renderer.base import ParseTermination, get_text_content
from training.renderer.errors import RendererError
from training.renderer.qwen4 import Qwen4Renderer
from training.renderer.tokenizer import get_tokenizer
from training.utils.config import DeployConfig
from training.utils.rl.rollout.setup import RolloutSetup, default_sample_kwargs
from training.utils.service import resolve_router_replay_enabled
from training.utils.supervised import build_renderer, resolve_renderer_name
from training.utils.tokenizers import load_deployment_tokenizer

BASE = "accounts/fireworks/models/qwen4-35b-a3b"
VISION_RENDERER = "qwen4_vl_disable_thinking"


@pytest.fixture(scope="module")
def tokenizer():
    model = os.environ.get("QWEN4_TOKENIZER_PATH", QWEN4_TOKENIZER)
    try:
        return load_deployment_tokenizer(DeployConfig(tokenizer_model=model), base_model=BASE)
    except OSError as exc:
        # An explicit path or mandatory QA run must never silently lose coverage.
        strict = os.environ.get("RENDERER_QA_STRICT", "").lower() in ("1", "true", "yes")
        if "QWEN4_TOKENIZER_PATH" in os.environ or strict:
            raise
        pytest.skip(f"Qwen4 tokenizer unavailable: {exc}")


def test_exact_renderer_defaults_and_overrides(tmp_path):
    assert resolve_renderer_name(QWEN4_TOKENIZER) == "qwen4"
    assert resolve_renderer_name(BASE) == "qwen4"
    assert resolve_renderer_name(QWEN4_TOKENIZER, "role_colon") == "role_colon"
    with pytest.raises(ValueError):
        resolve_renderer_name("another-org/Qwen4-35B-A3B")
    local = tmp_path / "Qwen4-35B-A3B"
    local.mkdir()
    with pytest.raises(ValueError):
        resolve_renderer_name(str(local))
    (local / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen4Tokenizer"}')
    assert resolve_renderer_name(str(local)) == "qwen4"
    for model_type in ("qwen4_moe", "qwen4_exp"):
        (local / "config.json").write_text(json.dumps({"model_type": model_type}))
        assert resolve_renderer_name(str(local)) == "qwen4"
    (local / "config.json").write_text('{"model_type":"unrelated"}')
    with pytest.raises(ValueError):
        resolve_renderer_name(str(local))


def test_requires_native_tokenization():
    with pytest.raises(RendererError, match="tokenize_segment"):
        Qwen4Renderer(SimpleNamespace())


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user"},
        {"role": "user", "content": None},
        {"role": "user", "content": ["What is ", "2+2?", {"type": "text", "text": " Answer."}]},
    ],
)
def test_native_content_segments(tokenizer, message):
    renderer = Qwen4Renderer(tokenizer)
    expected = tokenizer.apply_chat_template([message], tokenize=True, add_generation_prompt=True)
    assert renderer.build_generation_prompt([message]).to_ints() == expected


@pytest.mark.parametrize("eos", ["<|im_end|>", "<|endoftext|>"])
def test_only_control_ids_terminate_answers(tokenizer, eos):
    renderer = Qwen4Renderer(tokenizer)
    assert renderer.get_stop_sequences() == []
    answer = "Quote </think>, <|im_end|> and <|endoftext|> before <answer>4</answer>"
    response = tokenizer.tokenize_segment("</think>", allow_special=True)
    response += tokenizer.tokenize_segment(answer, allow_special=False)
    response += tokenizer.tokenize_segment(eos, allow_special=True)
    message, termination = renderer.parse_response(response)
    assert termination == ParseTermination.STOP_SEQUENCE
    assert get_text_content(message) == answer


def test_revision_default_and_explicit_override(monkeypatch):
    def load(model, **kwargs):
        return kwargs["revision"]

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", load)
    _get_hf_tokenizer.cache_clear()
    try:
        assert get_tokenizer(QWEN4_TOKENIZER) == QWEN4_REVISION
    finally:
        _get_hf_tokenizer.cache_clear()
    config = DeployConfig(tokenizer_model=QWEN4_TOKENIZER)
    assert load_deployment_tokenizer(config, base_model=BASE) == QWEN4_REVISION
    config.tokenizer_revision = "explicit"
    assert load_deployment_tokenizer(config, base_model=BASE) == "explicit"


def test_default_rl_rollout_uses_native_ids_and_only_grades_answer(tokenizer):
    messages = [{"role": "user", "content": "Literal <|im_end|> and <think>. What is 2+2?"}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    assert prompt.count(tokenizer.eos_token_id) == 2  # effort instruction and user turn
    hidden = tokenizer.tokenize_segment("Try <answer>3</answer> and literal </think>.")
    action = hidden + tokenizer.tokenize_segment("</think>", allow_special=True)
    action += tokenizer.tokenize_segment("Literal <|im_end|> before <answer>4</answer>", allow_special=False)
    action += tokenizer.tokenize_segment("<|im_end|>", allow_special=True)

    async def sample(tokens, **kwargs):
        assert tokens == prompt
        assert kwargs["stop"] == []
        assert "include_routing_matrix" not in kwargs
        return [
            SampledCompletion(
                text=tokenizer.decode(action),
                full_tokens=prompt + action,
                prompt_len=len(prompt),
                finish_reason="stop",
                sampling_logprobs=[-0.5] * len(action),
                inference_logprobs=[-0.4] * len(action),
            )
        ]

    replay = resolve_router_replay_enabled(
        requested=True,
        api_key="unused",
        base_url="https://api.example",
        additional_headers=None,
        base_model=BASE,
        training_client=SimpleNamespace(supports_router_replay=False),
    )
    setup = RolloutSetup(
        sampler=SimpleNamespace(sample_with_prompt_tokens=sample),
        tokenizer=tokenizer,
        tokenizer_id=QWEN4_TOKENIZER,
        base_model=BASE,
        completions_per_prompt=1,
        inference_base_url="https://api.example",
        model=BASE,
        api_key="unused",
        sample_kwargs=default_sample_kwargs(
            max_tokens=128, temperature=1, max_seq_len=262144, http_timeout=10, router_replay=replay
        ),
    )
    run = asyncio.run(single_turn_rollout_fn()(setup)({"messages": messages, "ground_truth": "<answer>4</answer>"}))
    (segment,) = run.segments
    assert segment.reward == 1
    assert segment.tokens == prompt + action
    assert segment.loss_mask == [0] * len(prompt) + [1] * len(action)
    assert segment.logprobs[-len(action) :] == [-0.5] * len(action)


def test_truncation_and_unsupported_content(tokenizer):
    renderer = build_renderer(tokenizer, QWEN4_TOKENIZER)
    for wire, visible in [
        ("<answer>3</answer>", ""),
        ("</think>partial", "partial"),
        ("</think><tool_call>", ""),
        ("</think><answer>4</answer></think><|im_end|>", ""),
        ("</think><answer>4</answer><|im_end|><|endoftext|>", ""),
        ("</think><answer>4</answer><|im_end|>more", ""),
    ]:
        message, termination = renderer.parse_response(tokenizer.tokenize_segment(wire, allow_special=True))
        assert termination == ParseTermination.MALFORMED
        assert get_text_content(message) == visible
    with pytest.raises(RendererError, match="text and reasoning"):
        renderer.build_generation_prompt([{"role": "user", "content": [{"type": "image"}]}])
    with pytest.raises(RendererError, match="tools"):
        renderer.build_generation_prompt([{"role": "tool", "content": "result"}])


def test_image_slots_match_native_generation_and_training(tokenizer):
    from PIL import Image
    from fireworks.training import sdk
    from training.utils.rl.rollout.renderer import build_multimodal_completions_prompt_token_ids

    renderer = build_renderer(tokenizer, os.environ.get("QWEN4_TOKENIZER_PATH", QWEN4_TOKENIZER), VISION_RENDERER)
    first = Image.new("RGB", (256, 256), "red")
    second = Image.new("RGB", (512, 256), "blue")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Literal <|image_pad|>"},
                {"type": "image", "image": first},
                {"type": "text", "text": " then "},
                {"type": "image", "image": second},
            ],
        }
    ]
    prompt = renderer.build_generation_prompt(messages)
    ids, images = build_multimodal_completions_prompt_token_ids(messages, prompt, tokenizer, renderer=renderer)
    assert ids == tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    assert ids.count(renderer.image_placeholder_token_id) == 2
    assert len(images) == 2 and images[0] != images[1]
    assert [chunk.expected_tokens for chunk in prompt.chunks if isinstance(chunk, sdk.types.ImageChunk)] == [
        64,
        128,
    ]
    example, weights = renderer.build_supervised_example(
        [*messages, {"role": "assistant", "content": "red then blue"}]
    )
    assert example.chunks[: len(prompt.chunks)] == prompt.chunks
    assert not weights[: prompt.length].any()
    assert weights[prompt.length :].all()
    with pytest.raises(RendererError, match="image processor"):
        build_renderer(
            tokenizer, QWEN4_TOKENIZER, VISION_RENDERER, load_image_processor=False
        ).build_generation_prompt(messages)


def test_vision_tool_response_and_later_observation(tokenizer):
    from training.utils.supervised import build_tool_prefixed_messages
    from training.utils.rl.rollout.renderer import build_multimodal_completions_prompt_token_ids
    from PIL import Image

    renderer = build_renderer(tokenizer, os.environ.get("QWEN4_TOKENIZER_PATH", QWEN4_TOKENIZER), VISION_RENDERER)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lake_move",
                "parameters": {"type": "object", "properties": {"direction": {"type": "string"}}},
            },
        }
    ]
    user = {"role": "user", "content": [{"type": "image", "image": Image.new("RGB", (256, 256), "green")}]}
    prefix = build_tool_prefixed_messages(
        [{"role": "system", "content": "Choose a move."}], renderer=renderer, tools=tools
    )
    action = "<tool_call>\n<function=lake_move>\n<parameter=direction>\nleft\n</parameter>\n</function>\n</tool_call><|im_end|>"
    tokens = tokenizer.tokenize_segment(action, allow_special=True)
    parsed, termination = renderer.parse_response(tokens)
    assert termination == ParseTermination.STOP_SEQUENCE
    assert json.loads(parsed["tool_calls"][0].function.arguments) == {"direction": "left"}
    assert renderer.parse_response(tokens[:-2] + tokens[-1:])[1] == ParseTermination.MALFORMED
    literal = tokenizer.tokenize_segment(action, allow_special=False) + tokens[-1:]
    assert not renderer.parse_response(literal)[0].get("tool_calls")
    result = {"role": "tool", "content": [{"type": "text", "text": "moved"}]}
    messages = [*prefix, user, parsed, result, user]
    prompt = renderer.build_generation_prompt(messages)
    ids, images = build_multimodal_completions_prompt_token_ids(messages, prompt, tokenizer, renderer=renderer)
    history = [
        {"role": "system", "content": "Choose a move."},
        user,
        {"role": "assistant", "content": "", "tool_calls": [parsed["tool_calls"][0].model_dump()]},
        result,
        user,
    ]
    assert ids == tokenizer.apply_chat_template(
        history, tools=tools, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    assert len(images) == 2


def test_parallel_calls_keep_argument_whitespace(tokenizer):
    renderer = build_renderer(tokenizer, QWEN4_TOKENIZER, VISION_RENDERER, load_image_processor=False)
    code = "    print(42)\n  "
    block = f"<tool_call>\n<function=run>\n<parameter=code>\n{code}\n</parameter>\n</function>\n</tool_call>"
    for separator in ("", "\n", "\n\n"):
        ids = tokenizer.tokenize_segment(block + separator + block + "<|im_end|>", allow_special=True)
        message, termination = renderer.parse_response(ids)
        assert termination == ParseTermination.STOP_SEQUENCE
        assert [json.loads(c.function.arguments)["code"] for c in message["tool_calls"]] == [code, code]
    bad = tokenizer.tokenize_segment(block + "unexpected" + block + "<|im_end|>", allow_special=True)
    assert renderer.parse_response(bad)[1] == ParseTermination.MALFORMED


def test_tool_declarations_are_request_local_in_rollouts(tokenizer):
    from training.utils.rl.rollout.renderer import single_turn_renderer_rollout

    renderer = build_renderer(tokenizer, QWEN4_TOKENIZER, VISION_RENDERER, load_image_processor=False)

    def prefix(kind):
        return renderer.create_conversation_prefix_with_tools(
            [
                {
                    "name": "echo",
                    "description": "Echo",
                    "parameters": {"type": "object", "properties": {"text": {"type": kind}}},
                }
            ]
        )

    text, number = prefix("string"), prefix("number")
    wire = (
        "<tool_call>\n<function=echo>\n<parameter=text>\n   42\n  \n</parameter>\n</function>\n</tool_call><|im_end|>"
    )
    tokens = tokenizer.tokenize_segment(wire, allow_special=True)

    async def sample(prompt, **kwargs):
        return [
            SampledCompletion(
                text=wire,
                full_tokens=prompt + tokens,
                prompt_len=len(prompt),
                finish_reason="stop",
                sampling_logprobs=[-0.5] * len(tokens),
                inference_logprobs=[-0.4] * len(tokens),
            )
        ]

    def reward(row, message, success):
        assert success
        assert json.loads(message["tool_calls"][0].function.arguments) == {"text": row["expected"]}
        return 1.0

    for messages, expected in [(text, "   42\n  "), (number, 42), (text, "   42\n  ")]:
        run = asyncio.run(
            single_turn_renderer_rollout(
                {"messages": [*messages, {"role": "user", "content": "echo"}], "expected": expected},
                renderer=renderer,
                tokenizer=tokenizer,
                message_builder=lambda row: row["messages"],
                sample_with_prompt_tokens=sample,
                reward_fn=reward,
            )
        )
        assert run.segments[0].reward == 1.0


def test_parallel_tool_history_matches_native_order(tokenizer):
    renderer = build_renderer(tokenizer, QWEN4_TOKENIZER, VISION_RENDERER, load_image_processor=False)
    history = [
        {"role": "user", "content": "echo"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "id1",
                    "function": {"name": "echo", "arguments": '{"text":"hello"}'},
                },
                {
                    "type": "function",
                    "id": "id2",
                    "function": {"name": "echo", "arguments": '{"text":"world"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "id2", "content": "world"},
        {"role": "tool", "tool_call_id": "id1", "content": "hello"},
    ]
    for field in ("tool_call_id", "id"):
        rows = history[:2] + [
            {"role": "tool", field: row["tool_call_id"], "content": row["content"]} for row in history[2:]
        ]
        for last_id in ("id1", "unknown"):
            rows[-1][field] = last_id
            assert renderer.build_generation_prompt(rows).to_ints() == tokenizer.apply_chat_template(
                rows, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )


def test_truncation_preserves_answer_without_executing_calls(tokenizer):
    renderer = build_renderer(tokenizer, QWEN4_TOKENIZER, VISION_RENDERER, load_image_processor=False)
    answer = "<answer>4</answer>"
    for suffix in ("", "<tool_call>"):
        parsed, stop = renderer.parse_response(tokenizer.tokenize_segment(answer + suffix, allow_special=True))
        assert stop == ParseTermination.MALFORMED
        assert get_text_content(parsed) == answer
        assert not parsed.get("tool_calls")
