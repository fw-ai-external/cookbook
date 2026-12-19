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
