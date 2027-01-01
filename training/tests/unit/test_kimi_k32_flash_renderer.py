"""Exact-token parity and TITO certification tests for Kimi K3.2 Flash.

Kimi K3.2 Flash shares Kimi K3/K3.1's tiktoken vocabulary and XTML framing while
introducing ``encoding_k32_flash.py``: a continuous 1..100 numeric
``thinking_effort`` scale and consecutive multipart text-part merging.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fireworks.training import sdk
from fireworks.training.sdk import TITOChatRequest
from PIL import Image

from training.examples.harbor_rl.tito.sidecar import build_sidecar_bundle
from training.renderer import ParseTermination, RendererError, get_renderer
from training.renderer.kimi_k3 import KimiK3RenderOptions
from training.renderer.kimi_k31 import KimiK31ImageTokenCounter, KimiK31Renderer
from training.renderer.kimi_k32_flash import (
    DEFAULT_EFFORT_VALUE,
    STOP_SEQUENCE,
    THINKING_EFFORT_MAPPINGS,
    THINKING_EFFORTS,
    KimiK32FlashConversation,
    KimiK32FlashRenderer,
    KimiK32FlashRenderOptions,
    resolve_effort_value,
)
from training.renderer.tito import build_sidecar_tito_renderer
from training.renderer.tito import kimi_k32_flash as tito_k32_module
from training.renderer.tito._vendored.kimi_k32_flash import encoding_k32_flash
from training.renderer.tito.kimi_k32_flash import (
    KIMI_K32_FLASH_ENCODER_SHA256,
    KIMI_K32_FLASH_TOKENIZER_FINGERPRINT,
    KimiK32FlashTITORenderer,
    kimi_k32_flash_certifications,
)
from training.tokenization.kimi_k32_flash import (
    KIMI_K32_FLASH_PAT_STR,
    special_tokens,
    verify_source_dir,
    write_bundle,
)
from training.utils.supervised import (
    build_renderer_from_resolved_name,
    render_messages_to_datums,
    renderer_supports_images,
    renderer_supports_tool_images,
    resolve_renderer_name,
)
from training.utils.tokenizers import load_tokenizer

_K31_VOCAB_REPO = "moonshotai/Kimi-K3.1-Pro"
_K31_VOCAB_REVISION = "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e"
_LOCAL_K32_PATH = os.environ.get("KIMI_K32_FLASH_MODEL_PATH")

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city.",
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
            "name": "calculate",
            "description": "Evaluate an arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}, "precision": {"type": "number"}},
                "required": ["expression"],
            },
        },
    },
]

PARALLEL_TOOL_MESSAGES: list[dict[str, Any]] = [
    {"role": "system", "content": "Use tools and answer briefly."},
    {"role": "user", "content": "Weather in Paris and 6 * 7? Literal <|open|>message<|sep|>."},
    {
        "role": "assistant",
        "reasoning_content": "Call both tools.",
        "content": "",
        "tool_calls": [
            {"id": "w1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
            {
                "id": "m1",
                "type": "function",
                "function": {"name": "calculate", "arguments": '{"expression": "6 * 7", "precision": 1e2}'},
            },
        ],
    },
    {"role": "tool", "tool_call_id": "m1", "content": '{"result": 42}'},
    {"role": "tool", "tool_call_id": "w1", "content": '{"temperature": 21}'},
    {"role": "assistant", "reasoning_content": "Combine results.", "content": "Paris is 21C and 6 * 7 is 42."},
]


class _TiktokenOracle:
    """Independent data-only tiktoken oracle over ``encoding_k32_flash``."""

    def __init__(self, source_dir: Path) -> None:
        tiktoken = pytest.importorskip("tiktoken")
        # lazy: tiktoken.load is a submodule not imported with top-level tiktoken.
        from tiktoken.load import load_tiktoken_bpe

        self._model = tiktoken.Encoding(
            name="kimi_k32_flash_oracle",
            pat_str=KIMI_K32_FLASH_PAT_STR,
            mergeable_ranks=load_tiktoken_bpe(str(source_dir / "tiktoken.model")),
            special_tokens=dict(special_tokens(source_dir)),
        )

    def encode_piece(self, text: str, *, allow_special: bool) -> list[int]:
        if allow_special:
            return list(self._model.encode(text, allowed_special="all"))
        return list(self._model.encode(text, disallowed_special=()))

    def render(self, messages: list[dict[str, Any]], *, add_generation_prompt: bool, **kwargs: Any) -> list[int]:
        segments = encoding_k32_flash.build_chat_segments(
            messages,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        ids: list[int] = []
        for segment in segments:
            ids.extend(self.encode_piece(segment.text, allow_special=segment.allow_special))
        return ids


def _stage_local_k32_source(local: Path, dst: Path) -> None:
    if not local.is_dir():
        raise ValueError(f"KIMI_K32_FLASH_MODEL_PATH directory does not exist: {local}")
    for required in ("tiktoken.model", "tokenizer_config.json"):
        src = local / required
        if not src.is_file():
            raise ValueError(f"Missing required file {required!r} in KIMI_K32_FLASH_MODEL_PATH {local}")
        shutil.copyfile(src, dst / required)
    if (local / "config.json").is_file():
        shutil.copyfile(local / "config.json", dst / "config.json")


@pytest.fixture(scope="module")
def staged_k32_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("kimi_k32_flash_source")
    if _LOCAL_K32_PATH:
        _stage_local_k32_source(Path(_LOCAL_K32_PATH), root)
    else:
        hub = pytest.importorskip("huggingface_hub")
        try:
            vocab = hub.hf_hub_download(_K31_VOCAB_REPO, "tiktoken.model", revision=_K31_VOCAB_REVISION)
            k31_cfg_path = hub.hf_hub_download(_K31_VOCAB_REPO, "tokenizer_config.json", revision=_K31_VOCAB_REVISION)
        except OSError as exc:
            pytest.skip(f"Shared Kimi tiktoken vocabulary unavailable: {exc}")
        shutil.copyfile(vocab, root / "tiktoken.model")
        k32_cfg = json.loads(Path(k31_cfg_path).read_text(encoding="utf-8"))
        k32_cfg["tokenizer_class"] = "KimiK32FlashTokenizer"
        k32_cfg["auto_map"] = {"AutoTokenizer": ["tokenization_kimi_k32_flash.KimiK32FlashTokenizer", None]}
        k32_cfg["model_max_length"] = 10485760
        (root / "tokenizer_config.json").write_text(json.dumps(k32_cfg, indent=2) + "\n", encoding="utf-8")
        (root / "config.json").write_text(json.dumps({"model_type": "kimi_k32_flash"}), encoding="utf-8")

    (root / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "media_proc_cfg": {
                    "in_patch_limit": 65536,
                    "patch_size": 14,
                    "merge_kernel_size": 3,
                    "fixed_output_tokens": None,
                    "patch_limit_on_one_side": 512,
                },
                "auto_map": {"AutoImageProcessor": "kimi_k32_flash_vision_processing.KimiK32FlashVisionProcessor"},
            }
        ),
        encoding="utf-8",
    )
    return verify_source_dir(root)


@pytest.fixture(scope="module")
def native_tokenizer(staged_k32_dir: Path) -> Any:
    loaded = load_tokenizer(str(staged_k32_dir), trust_remote_code=True)
    assert loaded.chat_template is None
    assert not type(loaded).__module__.startswith("transformers_modules.")
    return loaded


@pytest.fixture(scope="module")
def oracle(staged_k32_dir: Path) -> _TiktokenOracle:
    return _TiktokenOracle(staged_k32_dir)


def _ids(model_input: sdk.ModelInput) -> list[int]:
    return [int(token) for token in model_input.to_ints()]


def _expanded_ids(model_input: sdk.ModelInput, placeholder_id: int) -> list[int]:
    expanded: list[int] = []
    for chunk in model_input.chunks:
        if isinstance(chunk, sdk.types.ImageChunk):
            expanded.extend([placeholder_id] * chunk.expected_tokens)
        else:
            expanded.extend(int(t) for t in chunk.tokens)
    return expanded


def test_vendored_encoder_matches_sha256_and_stdlib_only() -> None:
    path = Path(encoding_k32_flash.__file__)
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == KIMI_K32_FLASH_ENCODER_SHA256
    tree = ast.parse(raw.decode("utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None
            imported.add(node.module)
    assert imported <= {"__future__", "json", "dataclasses", "typing"}


def test_renderer_and_tito_effort_constants_stay_synchronized() -> None:
    assert tito_k32_module.DEFAULT_EFFORT_VALUE == DEFAULT_EFFORT_VALUE == 75
    assert tito_k32_module.THINKING_EFFORTS == THINKING_EFFORTS == tuple(THINKING_EFFORT_MAPPINGS)


def test_stage_local_k32_source_reports_missing_file_and_directory(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(ValueError, match=str(missing_dir)):
        _stage_local_k32_source(missing_dir, tmp_path / "dst1")

    empty_dir = tmp_path / "empty_ckpt"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match=r"tiktoken\.model.*" + empty_dir.name):
        _stage_local_k32_source(empty_dir, tmp_path / "dst2")


@pytest.mark.parametrize(
    ("effort", "value", "expected"),
    [
        ("max", None, 100),
        ("xhigh", None, 75),
        ("high", None, 75),
        ("medium", None, 75),
        (None, None, 75),
        (True, None, 75),
        ("low", None, 50),
        ("minimal", None, 50),
        ("none", None, 0),
        (False, None, 0),
        ("max", 40, 40),
        ("low", 0, 0),
        (35, None, 35),
        ({"effort": "low"}, None, 50),
        ({"reasoning_effort_value": 88}, None, 88),
    ],
)
def test_resolve_effort_value_matches_serving(effort: Any, value: int | None, expected: int) -> None:
    assert resolve_effort_value(effort, value) == expected


def test_options_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="Use reasoning_effort or reasoning_effort_value"):
        KimiK32FlashRenderOptions(thinking_effort="max")
    with pytest.raises(ValueError, match="Specify at most one"):
        KimiK32FlashRenderOptions(reasoning_effort="low", reasoning_effort_value=20)
    with pytest.raises(ValueError, match="reasoning_effort must be None or one of"):
        KimiK32FlashRenderOptions(reasoning_effort="ultra")
    for bad in (0, 101, -1, True):
        with pytest.raises(ValueError, match="1 to 100"):
            KimiK32FlashRenderOptions(reasoning_effort_value=bad)  # type: ignore[arg-type]


def test_default_tier_and_disabled_renderers_match_oracle(native_tokenizer: Any, oracle: _TiktokenOracle) -> None:
    renderer = get_renderer("kimi_k32_flash", native_tokenizer)
    assert isinstance(renderer, KimiK32FlashRenderer)
    assert isinstance(renderer, KimiK31Renderer)
    assert resolve_renderer_name("moonshotai/Kimi-K3.2-Flash") == "kimi_k32_flash"
    assert resolve_renderer_name("accounts/fireworks/models/kimi-k3p2-flash") == "kimi_k32_flash"

    prompt_ids = _ids(renderer.build_generation_prompt(PARALLEL_TOOL_MESSAGES[:-1], role="assistant"))
    expected = oracle.render(
        PARALLEL_TOOL_MESSAGES[:-1],
        tools=None,
        add_generation_prompt=True,
        thinking=True,
        reasoning_effort_value=DEFAULT_EFFORT_VALUE,
    )
    assert prompt_ids == expected
    decoded = native_tokenizer.decode(prompt_ids)
    assert "thinking_effort=75" in decoded
    assert "1e2" in decoded

    supervised_input, weights = renderer.build_supervised_example(PARALLEL_TOOL_MESSAGES)
    supervised_ids = _ids(supervised_input)
    expected_sup = oracle.render(
        PARALLEL_TOOL_MESSAGES,
        add_generation_prompt=False,
        thinking=True,
        reasoning_effort_value=DEFAULT_EFFORT_VALUE,
    )
    assert supervised_ids == expected_sup
    assert weights[-1].item() == 0.0  # trailing <|end_of_msg|> is weight 0

    for effort, mapped in THINKING_EFFORT_MAPPINGS.items():
        pinned = get_renderer(f"kimi_k32_flash_{effort}", native_tokenizer)
        pinned_ids = _ids(pinned.build_generation_prompt([{"role": "user", "content": "Hi"}]))
        assert pinned_ids == oracle.render(
            [{"role": "user", "content": "Hi"}],
            add_generation_prompt=True,
            thinking=True,
            reasoning_effort=effort,
        )
        assert f"thinking_effort={mapped}" in native_tokenizer.decode(pinned_ids)

    disabled = get_renderer("kimi_k32_flash_disable_thinking", native_tokenizer)
    disabled_ids = _ids(disabled.build_generation_prompt([{"role": "user", "content": "Hi"}]))
    assert disabled_ids == oracle.render([{"role": "user", "content": "Hi"}], add_generation_prompt=True, thinking=False)
    assert "thinking_effort=" not in native_tokenizer.decode(disabled_ids)

    sampled = oracle.encode_piece(
        "Step 1.<|close|>think<|sep|><|open|>response<|sep|>42<|close|>response<|sep|><|close|>message<|sep|>",
        allow_special=True,
    )
    parsed_msg, termination = renderer.parse_response(sampled)
    assert termination is ParseTermination.STOP_SEQUENCE
    assert parsed_msg == {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "Step 1."}, {"type": "text", "text": "42"}],
    }


def test_consecutive_text_parts_merge_and_training_rejects_images(
    staged_k32_dir: Path, native_tokenizer: Any, oracle: _TiktokenOracle
) -> None:
    for name in (
        "kimi_k32_flash",
        "kimi_k32_flash_disable_thinking",
        *(f"kimi_k32_flash_{e}" for e in THINKING_EFFORTS),
    ):
        assert renderer_supports_images(name) is True
        assert renderer_supports_tool_images(name) is True

    counter = KimiK31ImageTokenCounter.from_pretrained(str(staged_k32_dir))
    inference_renderer = KimiK32FlashRenderer(native_tokenizer, image_processor=counter)

    hel_tokens = oracle.encode_piece("hel", allow_special=False)
    lo_tokens = oracle.encode_piece("lo", allow_special=False)
    hello_tokens = oracle.encode_piece("hello", allow_special=False)
    assert hello_tokens != hel_tokens + lo_tokens

    split_text = [{"role": "user", "content": [{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]}]
    joined_text = [{"role": "user", "content": "hello"}]
    split_ids = _ids(inference_renderer.build_generation_prompt(split_text))
    joined_ids = _ids(inference_renderer.build_generation_prompt(joined_text))
    assert split_ids == joined_ids
    assert split_ids == oracle.render(split_text, add_generation_prompt=True, reasoning_effort_value=75)

    img = Image.new("RGB", (84, 84))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_png = buf.getvalue()
    mm_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hel"},
                {"type": "image", "image": raw_png},
                {"type": "text", "text": "lo"},
            ],
        }
    ]
    mm_input = inference_renderer.build_generation_prompt(mm_messages)
    image_chunks = [c for c in mm_input.chunks if isinstance(c, sdk.types.ImageChunk)]
    assert len(image_chunks) == 1
    # 84 / (14 * 3) = 2 patches per side -> 4 visual tokens with merge_kernel_size=3.
    assert image_chunks[0].expected_tokens == 4

    expanded_prompt = (
        "<|media_begin|>image 84x84<|media_content|>"
        + "<|media_pad|>" * 4
        + "<|media_end|>"
    )
    oracle_mm = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hel"},
                {"type": "image", "image": "<|kimi_image_placeholder|>"},
                {"type": "text", "text": "lo"},
            ],
        }
    ]
    expected_mm_ids = oracle.render(
        oracle_mm,
        add_generation_prompt=True,
        reasoning_effort_value=75,
        image_prompts=[expanded_prompt],
    )
    actual_mm_ids = _expanded_ids(mm_input, inference_renderer.image_placeholder_token_id)
    assert actual_mm_ids == expected_mm_ids
    assert all(actual_mm_ids[i : i + len(hello_tokens)] != hello_tokens for i in range(len(actual_mm_ids)))

    # Supervised training supports user and tool images when resolved from a checkpoint with preprocessor_config.json.
    sft_user_image = [*mm_messages, {"role": "assistant", "content": "ok"}]
    user_model_input, user_weights = inference_renderer.build_supervised_example(sft_user_image)
    assert any(isinstance(c, sdk.types.ImageChunk) for c in user_model_input.chunks)
    assert float(user_weights.sum()) > 0

    resolved_training_renderer = build_renderer_from_resolved_name(
        native_tokenizer, str(staged_k32_dir), "kimi_k32_flash"
    )
    assert resolved_training_renderer.image_processor is not None
    user_datums = render_messages_to_datums(sft_user_image, renderer=resolved_training_renderer)
    assert len(user_datums) == 1

    sft_tool_image = [
        {"role": "user", "content": "inspect"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"LA"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "image", "image": raw_png}]},
        {"role": "assistant", "content": "done"},
    ]
    tool_datums = render_messages_to_datums(sft_tool_image, renderer=resolved_training_renderer)
    assert len(tool_datums) == 1


def test_prepare_conversation_and_weighted_sft_rows(native_tokenizer: Any) -> None:
    renderer = get_renderer("kimi_k32_flash", native_tokenizer)
    assert isinstance(renderer, KimiK32FlashRenderer)

    for effort, expected_serving_val in (("low", 50), ("medium", 75), ("high", 75), ("xhigh", 75), ("max", 100)):
        conv = renderer.prepare_conversation(
            [{"role": "user", "content": "Solve."}],
            tools=TOOLS,
            request_kwargs={"reasoning_effort": effort, "tool_choice": "required"},
        )
        assert isinstance(conv, KimiK32FlashConversation)
        assert conv.options == KimiK32FlashRenderOptions(
            thinking=True, reasoning_effort_value=expected_serving_val, tool_choice="required"
        )
        assert f"thinking_effort={expected_serving_val}" in native_tokenizer.decode(
            _ids(renderer.build_generation_prompt(conv))
        )

    for tier, mapped_val in THINKING_EFFORT_MAPPINGS.items():
        pinned = get_renderer(f"kimi_k32_flash_{tier}", native_tokenizer)
        explicit_conv = renderer.prepare_conversation(
            [{"role": "user", "content": "Solve."}],
            request_kwargs={"reasoning_effort_value": mapped_val},
        )
        assert _ids(renderer.build_generation_prompt(explicit_conv)) == _ids(
            pinned.build_generation_prompt([{"role": "user", "content": "Solve."}])
        )

    off_conv = renderer.prepare_conversation(
        [{"role": "user", "content": "Quiet."}],
        request_kwargs={"reasoning_effort": "none"},
    )
    assert off_conv.options == KimiK32FlashRenderOptions(thinking=False)

    misconfigured = KimiK32FlashRenderer(native_tokenizer)
    misconfigured.default_options = KimiK3RenderOptions()
    with pytest.raises(TypeError, match="KimiK32FlashRenderOptions"):
        misconfigured.prepare_conversation([{"role": "user", "content": "hi"}])

    weighted_messages = [
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "reasoning_content": "r1", "content": "a1", "weight": 0},
        {"role": "user", "content": "Turn 2"},
        {"role": "assistant", "reasoning_content": "r2", "content": "a2", "weight": 1},
    ]
    unweighted_messages = [{k: v for k, v in msg.items() if k != "weight"} for msg in weighted_messages]
    weighted_datums = render_messages_to_datums(weighted_messages, renderer=renderer)
    unweighted_datums = render_messages_to_datums(unweighted_messages, renderer=renderer)
    assert len(weighted_datums) == len(unweighted_datums) == 1
    assert weighted_datums[0].token_ids == unweighted_datums[0].token_ids
    assert any(w > 0 for w in weighted_datums[0].token_weights)
    for w_weighted, w_unweighted in zip(weighted_datums[0].token_weights, unweighted_datums[0].token_weights):
        if w_weighted > 0:
            assert w_unweighted > 0

    with pytest.raises(ValueError, match="developer"):
        renderer.build_generation_prompt([{"role": "developer", "content": "not supported"}])


def test_tito_bundle_certifications_and_roundtrip(
    staged_k32_dir: Path, oracle: _TiktokenOracle, tmp_path: Path
) -> None:
    bundle_dir = tmp_path / "k32_tito_bundle"
    fingerprint = write_bundle(bundle_dir, source_dir=staged_k32_dir)
    assert fingerprint == KIMI_K32_FLASH_TOKENIZER_FINGERPRINT

    bundle_tok = load_tokenizer(str(bundle_dir))
    certs = kimi_k32_flash_certifications()
    assert {next(iter(c.renderer_names)) for c in certs} == {
        "kimi_k32_flash",
        *(f"kimi_k32_flash_{e}" for e in THINKING_EFFORTS),
    }

    tito = build_sidecar_tito_renderer(bundle_tok, "kimi_k32_flash")
    assert isinstance(tito, KimiK32FlashTITORenderer)
    assert tito.stop_sequences(TITOChatRequest(model="k32", messages=[{"role": "user", "content": "hi"}])) == (
        STOP_SEQUENCE,
    )

    req = TITOChatRequest.from_openai(
        {
            "model": "accounts/fireworks/models/kimi-k3p2-flash",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Compute "}, {"type": "text", "text": "6 * 7."}]},
            ],
            "tools": TOOLS,
        }
    )
    prompt_tokens = list(tito.render_conversation_tokens(req))
    expected_tokens = oracle.render(
        [{"role": "user", "content": [{"type": "text", "text": "Compute "}, {"type": "text", "text": "6 * 7."}]}],
        tools=TOOLS,
        add_generation_prompt=True,
        thinking=True,
        reasoning_effort_value=DEFAULT_EFFORT_VALUE,
    )
    assert prompt_tokens == expected_tokens

    sidecar_work = tmp_path / "sidecar_extract"
    setup = SimpleNamespace(
        tokenizer=bundle_tok,
        tokenizer_id=bundle_tok.name_or_path,
        model="accounts/fireworks/models/kimi-k3p2-flash",
    )
    sidecar_zip = build_sidecar_bundle(setup, sidecar_work, renderer_name="kimi_k32_flash")
    with zipfile.ZipFile(sidecar_zip.path) as archive:
        archive.extractall(sidecar_work)

    probe = """
import json, sys
from pathlib import Path
from fireworks.training.sdk import TITOChatRequest
from training.renderer.tito.registry import _load_sidecar_tito_runtime
_, sidecar_renderer = _load_sidecar_tito_runtime(Path("tokenizer"), "kimi_k32_flash")
req = TITOChatRequest.from_openai(json.loads(sys.stdin.read()))
print(json.dumps(list(sidecar_renderer.render_conversation_tokens(req))))
assert "torch" not in sys.modules
assert "tiktoken" not in sys.modules
"""
    probe_proc = subprocess.run(
        [sys.executable, "-c", probe],
        env={
            "PATH": os.environ.get("PATH", os.defpath),
            "PYTHONPATH": os.pathsep.join([str(sidecar_work / "python-sdk"), str(sidecar_work / "cookbook")]),
        },
        input=json.dumps(req.wire_value()),
        capture_output=True,
        check=True,
        text=True,
        cwd=sidecar_work,
    )
    assert json.loads(probe_proc.stdout) == prompt_tokens

    completion_str = (
        "Let me calculate.<|close|>think<|sep|><|open|>response<|sep|><|close|>response<|sep|>"
        '<|open|>tools<|sep|><|open|>call tool="calculate" index="1"<|sep|>'
        '<|open|>argument key="expression" type="string"<|sep|>6 * 7<|close|>argument<|sep|>'
        '<|open|>argument key="precision" type="number"<|sep|>1e2<|close|>argument<|sep|>'
        "<|close|>call<|sep|><|close|>tools<|sep|><|close|>"
    )
    completion_ids = oracle.encode_piece(completion_str, allow_special=True)
    parsed = tito.parse_assistant(req, completion_ids, "", "stop")
    response_msg = dict(parsed.response_message)
    assert parsed.output_kind == "tool_calls"
    assert response_msg["reasoning_content"] == "Let me calculate."
    assert response_msg["tool_calls"][0]["function"]["arguments"] == '{"expression":"6 * 7","precision":1e2}'

    call_id = response_msg["tool_calls"][0]["id"]
    followup_req = TITOChatRequest.from_openai(
        {
            "model": "accounts/fireworks/models/kimi-k3p2-flash",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Compute "}, {"type": "text", "text": "6 * 7."}]},
                response_msg,
                {"role": "tool", "tool_call_id": call_id, "content": "42"},
            ],
            "tools": TOOLS,
        }
    )
    followup_tokens = list(tito.render_conversation_tokens(followup_req))
    full_checkpoint = prompt_tokens + completion_ids
    assert followup_tokens[: len(full_checkpoint)] == full_checkpoint

    tito_low = build_sidecar_tito_renderer(bundle_tok, "kimi_k32_flash_low")
    low_tokens = list(tito_low.render_conversation_tokens(req))
    assert "thinking_effort=20" in bundle_tok.decode(low_tokens)
    assert tito_low.render_contract_id(req) != tito.render_contract_id(req)
