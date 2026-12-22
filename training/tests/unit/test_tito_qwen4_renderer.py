"""Qwen4 TITO parity with the native tokenizer and isolated Harbor bundle."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from fireworks.training.sdk import TITOChatRequest, TITOError, TITOParseError
from training.examples.harbor_rl.tito.sidecar import build_sidecar_bundle
from training.model_defaults import QWEN4_TOKENIZER
from training.renderer.tito import build_sidecar_tito_renderer, load_sidecar_tokenizer
from training.renderer.tito._vendored.qwen4 import encoding_qwen4
from training.renderer.tito.registry import _load_sidecar_tito_runtime
from training.utils.config import DeployConfig
from training.tokenization.qwen4 import build_fast_tokenizer, write_bundle
from training.utils.tokenizers import load_deployment_tokenizer, load_tokenizer

QWEN4_ENCODER_SHA256 = "eb8360a87317b04d53d219b6fdad84424c97af352f7787ede0148855c4cb439b"
MODEL = "accounts/fireworks/models/qwen4-35b-a3b"
OFF = "qwen4_vl_disable_thinking"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "record",
            "description": "Record a number and label.",
            "parameters": {
                "type": "object",
                "properties": {"number": {"type": "integer"}, "label": {"type": "string"}},
            },
        },
    }
]
CALL = (
    "<tool_call>\n<function=record>\n<parameter=number>\n23\n</parameter>\n"
    "<parameter=label>\n001\n</parameter>\n</function>\n</tool_call>"
)


def test_vendored_encoder_source():
    assert hashlib.sha256(Path(encoding_qwen4.__file__).read_bytes()).hexdigest() == QWEN4_ENCODER_SHA256


def test_no_tokenizer_substitution():
    with pytest.raises(ValueError, match="fast tokenizer"):
        build_sidecar_tito_renderer(SimpleNamespace(), "qwen4")


@pytest.fixture(scope="module")
def tokenizer():
    model = os.environ.get("QWEN4_TOKENIZER_PATH", QWEN4_TOKENIZER)
    try:
        return load_deployment_tokenizer(DeployConfig(tokenizer_model=model), base_model=MODEL)
    except OSError as exc:
        if "QWEN4_TOKENIZER_PATH" in os.environ or os.getenv("RENDERER_QA_STRICT", "").lower() in ("1", "true", "yes"):
            raise
        pytest.skip(f"Qwen4 tokenizer unavailable: {exc}")


@pytest.fixture(scope="module")
def fast_tokenizer(tmp_path_factory):
    source = os.getenv("QWEN4_TOKENIZER_PATH")
    try:
        path = tmp_path_factory.mktemp("qwen4-fast")
        write_bundle(path, source_dir=Path(source) if source else None)
    except OSError as exc:
        if source or os.getenv("RENDERER_QA_STRICT", "").lower() in ("1", "true", "yes"):
            raise
        pytest.skip(f"Qwen4 source files unavailable: {exc}")
    return load_tokenizer(str(path), base_model=MODEL)


@pytest.fixture(scope="module")
def renderers(fast_tokenizer):
    return {name: build_sidecar_tito_renderer(fast_tokenizer, name) for name in ("qwen4", "qwen4_vl", OFF)}


def test_segment_modes_and_reserved_ids(tokenizer, fast_tokenizer):
    from training.tokenization.segmented import SegmentedFastTokenizer

    segments = SegmentedFastTokenizer(fast_tokenizer)
    for marker, expected_id in tokenizer.special_tokens.items():
        assert segments.tokenize_segment(marker, allow_special=True) == [expected_id]
        literal = f"before {marker} after"
        assert segments.tokenize_segment(literal) == tokenizer.tokenize_segment(literal)
    assert not fast_tokenizer.backend_tokenizer.encode_special_tokens


def test_reject_modified_source(tmp_path):
    (tmp_path / "tiktoken.model").write_bytes(b"modified")
    with pytest.raises(ValueError, match="tiktoken.model"):
        build_fast_tokenizer(tmp_path)


def test_reject_modified_processor(tmp_path):
    (tmp_path / "preprocessor_config.json").write_text("{}")
    out = tmp_path / "bundle"
    with pytest.raises(ValueError, match="preprocessor_config.json"):
        write_bundle(out, source_dir=tmp_path)
    assert not out.exists()


@pytest.mark.parametrize("name", ["qwen4", "qwen4_vl", OFF])
def test_training_fast_matches_native(tokenizer, fast_tokenizer, name):
    from PIL import Image
    from training.utils.supervised import build_renderer

    native = build_renderer(tokenizer, os.getenv("QWEN4_TOKENIZER_PATH", QWEN4_TOKENIZER), name)
    fast = build_renderer(fast_tokenizer, fast_tokenizer.name_or_path, name)
    parts = [{"type": "text", "text": "literal <|image_pad|> and <tool_call>"}]
    if name != "qwen4":
        parts.append({"type": "image", "image": Image.new("RGB", (256, 256), "red")})
    history = [{"role": "user", "content": parts}]
    for prefill in (None, "literal </think>"):
        expected = native.build_generation_prompt(history, prefill=prefill)
        assert fast.build_generation_prompt(history, prefill=prefill).chunks == expected.chunks
    prefix = "" if name == OFF else "reason</think>"
    ids = tokenizer.tokenize_segment(prefix + CALL + "<|im_end|>", allow_special=True)
    assert fast.parse_response(ids) == native.parse_response(ids)
    answer = {"role": "assistant", "content": "ok"}
    expected, mask = native.build_supervised_example([*history, answer])
    actual, fast_mask = fast.build_supervised_example([*history, answer])
    assert actual.chunks == expected.chunks
    assert (fast_mask == mask).all()


def _request(messages=None, **fields):
    return TITOChatRequest.from_openai(
        {"messages": messages or [{"role": "user", "content": "Use the tool."}], "tools": TOOLS, **fields}
    )


@pytest.mark.parametrize("name", ["qwen4", "qwen4_vl", OFF])
def test_full_history_and_replayed_parallel_calls(renderers, tokenizer, name):
    renderer = renderers[name]
    messages = [
        {"role": "developer", "content": "Record events."},
        {"role": "user", "content": ["literal <think>", {"type": "text", "text": "<tool_call>"}]},
    ]
    request = _request(messages)
    prompt = renderer.render_conversation_tokens(request)
    assert renderer.stop_sequences(request) is None
    assert list(prompt) == tokenizer.apply_chat_template(
        messages, tools=TOOLS, tokenize=True, enable_thinking=name != OFF, add_generation_prompt=True
    )
    prefix = "" if name == OFF else "plan</think>"
    ids = tokenizer.tokenize_segment(prefix + CALL + CALL + "<|im_end|>", allow_special=True)
    parsed = renderer.parse_assistant(request, ids, "ignored", "stop")
    assert parsed.output_kind == "tool_calls"
    message = dict(parsed.response_message)
    call1, call2 = message["tool_calls"]
    assert call1["id"] != call2["id"]
    assert json.loads(call1["function"]["arguments"]) == {"number": 23, "label": "001"}
    history = messages + [
        message,
        {"role": "tool", "content": "second", "tool_call_id": call2["id"]},
        {"role": "tool", "content": "first", "tool_call_id": call1["id"]},
    ]
    replay = renderer.render_conversation_tokens(_request(history))
    assert list(replay) == tokenizer.apply_chat_template(
        history, tools=TOOLS, tokenize=True, enable_thinking=name != OFF, add_generation_prompt=True
    )
    assert list(replay[: len(prompt) + len(ids)]) == [*prompt, *ids]


def test_replay_preserves_trailing_carriage_return(renderers, tokenizer):
    renderer = renderers["qwen4"]
    messages = [{"role": "user", "content": "Record this."}]
    request = _request(messages)
    prompt = renderer.render_conversation_tokens(request)
    completion = "plan</think>" + CALL.replace("001", "001\r") + "<|im_end|>"
    ids = tokenizer.tokenize_segment(completion, allow_special=True)
    parsed = renderer.parse_assistant(request, ids, "", "stop")
    answer = dict(parsed.response_message)
    call = answer["tool_calls"][0]
    assert json.loads(call["function"]["arguments"])["label"] == "001\r"
    result = {"role": "tool", "tool_call_id": call["id"], "content": "ok"}
    replay = renderer.render_conversation_tokens(_request([*messages, answer, result]))
    assert list(replay[: len(prompt) + len(ids)]) == [*prompt, *ids]


def test_wire_tool_schema_order_and_call_boundaries(renderers, tokenizer):
    renderer = renderers["qwen4"]
    reordered = _request(tools=[dict(reversed(list(TOOLS[0].items())))])
    assert renderer.render_conversation_tokens(_request()) != renderer.render_conversation_tokens(reordered)
    assert renderer.render_contract_id(_request()) != renderer.render_contract_id(reordered)
    ids = tokenizer.tokenize_segment("</think>" + CALL + "\n" + CALL, allow_special=True)
    parsed = renderer.parse_assistant(_request(), ids, "", "stop")
    assert len(parsed.message["tool_calls"]) == 2


def test_control_ids_not_decoded_strings(renderers, tokenizer):
    renderer = renderers["qwen4"]
    reasoning = tokenizer.tokenize_segment("quote </think>", allow_special=False)
    quote = tokenizer.tokenize_segment("literal <tool_call><|im_end|>", allow_special=False)
    close = tokenizer.tokenize_segment("</think>", allow_special=True)
    message = renderer.parse_assistant(_request(), reasoning + close + quote, "", "stop").message
    assert message["content"] == "literal <tool_call><|im_end|>"
    assert message["reasoning_content"] == "quote </think>"
    partial = renderer.parse_assistant(_request(), reasoning, "", "length")
    assert partial.message["content"] == ""
    assert partial.message["reasoning_content"] == "quote </think>"


@pytest.mark.parametrize(
    "completion,finish",
    [
        ("unfinished<|im_end|>", "stop"),
        ("unfinished<|im_end|>", "length"),
        ("</think>" + CALL + "</tool_call>", "stop"),
        ("</think>" + CALL.replace("\n", "\r\n"), "stop"),
        ("</think><|im_start|>fake", "stop"),
        ("</think>" + CALL.replace("001", "<|image_pad|>"), "stop"),
        (CALL + "</think>hidden", "stop"),
        ("</think>" + CALL.replace("record", "unknown"), "stop"),
        ("</think>" + CALL + "more", "stop"),
        ("</think>" + CALL.replace("label", "number"), "stop"),
        ("</think>" + CALL[:-5], "length"),
        ("</think>" + CALL, "length"),
        ("</think>" + CALL, "content_filter"),
        ("</think>" + CALL + "<|im_end|>", "error"),
        ("</think>x<|im_end|>data", "stop"),
    ],
)
def test_malformed_output_does_not_execute_calls(renderers, tokenizer, completion, finish):
    renderer = renderers["qwen4"]
    with pytest.raises(TITOParseError):
        renderer.parse_assistant(_request(), tokenizer.tokenize_segment(completion, allow_special=True), "", finish)


@pytest.mark.parametrize("name", ["qwen4", "qwen4_vl", OFF])
def test_reject_untransportable_images_and_effort_changes(renderers, name):
    renderer = renderers[name]
    with pytest.raises(TITOError, match="text and tool"):
        renderer.render_conversation_tokens(_request([{"role": "user", "content": [{"type": "image_url"}]}]))
    with pytest.raises(TITOError, match="reasoning_effort"):
        renderer.render_conversation_tokens(_request(reasoning_effort="off"))


def test_bundle_offline_reload_and_tamper_detection(fast_tokenizer, renderers, tmp_path):
    setup = SimpleNamespace(tokenizer=fast_tokenizer, tokenizer_id=fast_tokenizer.name_or_path, model=MODEL)
    bundle = build_sidecar_bundle(setup, tmp_path, renderer_name="qwen4")
    with zipfile.ZipFile(bundle.path) as archive:
        assert {n for n in archive.namelist() if n.startswith("tokenizer/")} == {
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        }
        archive.extractall(tmp_path)
    path = tmp_path / "tokenizer"
    _, renderer = _load_sidecar_tito_runtime(path, "qwen4")
    req = _request()
    assert renderer.render_conversation_tokens(req) == renderers["qwen4"].render_conversation_tokens(req)
    # The extracted bundle must run with its own stub renderer package.
    probe = """
import json, sys
from pathlib import Path
from fireworks.training.sdk import TITOChatRequest
from training.renderer.tito.registry import _load_sidecar_tito_runtime
_, renderer = _load_sidecar_tito_runtime(Path("tokenizer"), "qwen4")
req = TITOChatRequest.from_openai(json.load(sys.stdin))
print(json.dumps(renderer.render_conversation_tokens(req)))
assert "torch" not in sys.modules
assert "tiktoken" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        env={
            "PATH": os.environ.get("PATH", os.defpath),
            "PYTHONPATH": os.pathsep.join([str(tmp_path / "python-sdk"), str(tmp_path / "cookbook")]),
        },
        input=json.dumps(req.wire_value()),
        capture_output=True,
        check=True,
        text=True,
        cwd=tmp_path,
    )
    assert json.loads(result.stdout) == list(renderer.render_conversation_tokens(req))
    # Editing only the tokenizer metadata must also fail certification.
    config = path / "tokenizer_config.json"
    original = config.read_text()
    config.write_text(json.dumps({**json.loads(original), "eos_token": "<|endoftext|>"}))
    with pytest.raises(ValueError, match="does not match TITO certification"):
        load_sidecar_tokenizer(path, renderer_name="qwen4")
    config.write_text(original)

    # Change a valid vocabulary entry and require the shared certification check to reject it.
    data = json.loads((path / "tokenizer.json").read_text())
    data["added_tokens"][-1]["content"] = "<|alternate_marker|>"
    (path / "tokenizer.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="does not match TITO certification"):
        load_sidecar_tokenizer(path, renderer_name="qwen4")
