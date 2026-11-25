"""Actual renderer/recipe entrypoints and older-SDK fallback on pinned plain data."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import pytest
import tiktoken
from tiktoken.load import load_tiktoken_bpe
from transformers import AutoTokenizer, dynamic_module_utils

from training.renderer import _tokenizer_utils as renderer
from training.utils import _kimi_k2_tokenizer_snapshot, kimi_k2_tokenizer as installed, tokenizers as recipes
from training.kimi_k2_identity import BASE, PROFILE_KEY, PROFILES, THINKING, COOKBOOK_THINKING_REVISION
from training.utils.kimi_native_tokenizer import KIMI_K3_K31_PAT_STR
from training.tests._tokenizer_identity_snapshot_generator import generate_k2_snapshot_text


@pytest.fixture(scope="module", params=list(PROFILES))
def data(request: pytest.FixtureRequest) -> tuple[str, Path, Any]:
    key = request.param
    profile = PROFILES[key]
    revision = COOKBOOK_THINKING_REVISION if key == THINKING else profile.revision
    configured = os.environ.get("KIMI_THINKING_DATA_ROOT")
    if configured:
        source = Path(configured).resolve() / ("thinking-cookbook" if key == THINKING else profile.repository.split("/")[-1])
    else:
        source = Path(
            huggingface_hub.snapshot_download(
                profile.repository,
                revision=revision,
                allow_patterns=list(profile.source_sha256),
            )
        )
    for name, digest in profile.source_sha256.items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
    entries = json.loads((source / "tokenizer_config.json").read_text())["added_tokens_decoder"]
    oracle = tiktoken.Encoding(
        name="independent-cookbook-k2",
        pat_str=KIMI_K3_K31_PAT_STR,
        mergeable_ranks=load_tiktoken_bpe(str(source / "tiktoken.model")),
        special_tokens={
            entries.get(str(index), {}).get("content", f"<|reserved_token_{index}|>"): index
            for index in range(163584, 163840)
        },
    )
    return key, source, oracle


@pytest.fixture(params=["sdk", "missing-sdk", "old-sdk"])
def backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    if request.param == "missing-sdk":
        monkeypatch.setattr(installed, "_load_sdk_module", lambda: None)
    elif request.param == "old-sdk":
        monkeypatch.setattr(installed, "_load_sdk_module", lambda: SimpleNamespace(KIMI_K2_TOKENIZER_CAPABILITY="old"))
    return request.param


def load(boundary: str, source: str) -> Any:
    if boundary == "renderer":
        return renderer.get_tokenizer(source)
    return recipes.load_tokenizer(source, trust_remote_code=True, local_files_only=True)


@pytest.fixture
def reader_probe(backend: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Keep source resolution, digest checks and SDK selection real; skip BPE construction."""

    def construct(cls: type, root: Path, **kwargs: Any) -> SimpleNamespace:
        assert kwargs["trust_remote_code"] is False
        assert kwargs["local_files_only"] is True
        return SimpleNamespace(reader=cls.__module__, profile=kwargs[PROFILE_KEY], directory=root.resolve())

    readers = [_kimi_k2_tokenizer_snapshot.TikTokenTokenizer]
    sdk_reader = getattr(installed._load_sdk_module(), "TikTokenTokenizer", None)
    if sdk_reader is not None:
        readers.append(sdk_reader)
    for reader in readers:
        monkeypatch.setattr(reader, "from_pretrained", classmethod(construct))
    return "fireworks.training.sdk.kimi_k2_tokenizer" if backend == "sdk" else _kimi_k2_tokenizer_snapshot.__name__


@pytest.mark.parametrize("boundary", ["renderer", "recipe"])
@pytest.mark.parametrize("dirname", ["opaque", "kimi-k2-thinking", "opaque:run-1", "moonshotai/Kimi-K3"])
def test_real_loaders_ignore_checkpoint_code_and_folder_spelling(
    data: tuple[str, Path, Any],
    reader_probe: str,
    boundary: str,
    dirname: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, source, _oracle = data
    destination = tmp_path / dirname
    destination.mkdir(parents=True)
    for name in PROFILES[key].source_sha256:
        shutil.copyfile(source / name, destination / name)
    marker = destination / "executed"
    (destination / "tokenization_kimi.py").write_text(f"open({str(marker)!r}, 'w').write('bad')\n")

    def reject(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("checkpoint code was requested")

    monkeypatch.setattr(dynamic_module_utils, "get_class_from_dynamic_module", reject)
    monkeypatch.setenv("HF_TRUST_REMOTE_CODE", "true")
    monkeypatch.chdir(tmp_path)
    renderer._get_hf_tokenizer.cache_clear()
    try:
        tokenizer = load(boundary, dirname)
        assert (tokenizer.reader, tokenizer.profile, tokenizer.directory) == (
            reader_probe,
            key,
            destination,
        )
        with_context = (
            renderer.get_tokenizer(dirname, base_model=dirname)
            if boundary == "renderer"
            else recipes.load_tokenizer(
                dirname,
                base_model=dirname,
                trust_remote_code=True,
                local_files_only=True,
            )
        )
        assert (with_context.reader, with_context.profile, with_context.directory) == (
            reader_probe,
            key,
            destination,
        )
        assert not marker.exists()
    finally:
        renderer._get_hf_tokenizer.cache_clear()


@pytest.mark.parametrize("boundary", ["renderer", "recipe"])
def test_saved_bundles_work_without_checkpoint_python(
    data: tuple[str, Path, Any],
    backend: str,
    boundary: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, source, oracle = data
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in PROFILES[key].source_sha256:
        (inputs / name).symlink_to(source / name)
    marker = tmp_path / "executed"
    (inputs / "tokenization_kimi.py").write_text(f"open({str(marker)!r}, 'w').close()")
    monkeypatch.setenv("HF_TRUST_REMOTE_CODE", "true")
    renderer._get_hf_tokenizer.cache_clear()
    original = load(boundary, str(inputs))
    assert not marker.exists()
    expected_module = (
        "fireworks.training.sdk.kimi_k2_tokenizer" if backend == "sdk" else _kimi_k2_tokenizer_snapshot.__name__
    )
    assert type(original).__module__ == expected_module
    for text in ["Hello 世界🙂\n", "[BOS]<think>x</think>[EOS]", "<|media_begin|>"]:
        for allow in [False, True]:
            ids = oracle.encode(text, allowed_special="all" if allow else set(), disallowed_special=())
            assert original.encode(text, allow_special_tokens=allow) == ids
            assert original.decode(ids) == text
            assert original.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) == text
    assert original.decode(original.bos_token_id, clean_up_tokenization_spaces=False) == "[BOS]"
    with pytest.raises(ValueError, match="keyword options"):
        original.decode([original.bos_token_id], clean_up_tokenization_spaces=True)
    saved = tmp_path / "saved"
    original.save_pretrained(saved)
    restored = load(boundary, str(saved))
    assert restored.init_kwargs[PROFILE_KEY] == key
    assert restored.encode("hi 世界 [EOS]") == oracle.encode("hi 世界 [EOS]", allowed_special="all")
    assert restored.all_special_ids == original.all_special_ids
    messages = [{"role": "user", "content": "hello"}]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                },
            },
        }
    ]
    assert restored.apply_chat_template(messages, tools=tools, tokenize=True) == original.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
    )
    assert not list(saved.glob("*.py"))
    with pytest.raises(ValueError):
        AutoTokenizer.from_pretrained(saved, trust_remote_code=False, local_files_only=True)
    renderer._get_hf_tokenizer.cache_clear()


@pytest.mark.parametrize("boundary", ["renderer", "recipe"])
def test_canonical_sources_keep_component_pins(
    data: tuple[str, Path, Any],
    reader_probe: str,
    boundary: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, source, _oracle = data
    calls = []

    def snapshot(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(source)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    renderer._get_hf_tokenizer.cache_clear()
    tokenizer = load(boundary, PROFILES[key].repository)
    assert (tokenizer.reader, tokenizer.profile, tokenizer.directory) == (
        reader_probe,
        key,
        source.resolve(),
    )
    assert len(calls) == 1
    expected_revision = COOKBOOK_THINKING_REVISION if key == THINKING else PROFILES[key].revision
    assert calls[0]["revision"] == expected_revision
    assert set(calls[0]["allow_patterns"]) == set(PROFILES[key].source_sha256)
    renderer._get_hf_tokenizer.cache_clear()


def test_import_failures_are_not_silently_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    error = ModuleNotFoundError("transitive dependency missing", name="tiktoken")

    def fail(_name: str) -> None:
        raise error

    monkeypatch.setattr(installed.importlib, "import_module", fail)
    with pytest.raises(ModuleNotFoundError) as raised:
        installed._load_sdk_module()
    assert raised.value is error


@pytest.mark.parametrize("revision", [None, "", "mirror-owned-revision"])
def test_thinking_base_preserves_foreign_tokenizer_revision(
    backend: str,
    revision: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    expected = object()

    def unavailable(*_args: Any, **_kwargs: Any) -> None:
        raise huggingface_hub.errors.EntryNotFoundError("no advisory metadata")

    def generic(source: str, **kwargs: Any) -> Any:
        calls.append((source, kwargs))
        return expected

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unavailable)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", generic)
    monkeypatch.setenv("HF_TRUST_REMOTE_CODE", "true")
    source = "customer/kimi-tokenizer-mirror"
    actual = recipes.load_tokenizer(
        source,
        tokenizer_revision=revision,
        base_model="moonshotai/Kimi-K2-Thinking",
        trust_remote_code=True,
        local_files_only=True,
    )
    assert actual is expected
    assert calls == [(source, {"revision": revision or None, "local_files_only": True, "trust_remote_code": False})]


@pytest.mark.parametrize("boundary", ["renderer", "recipe"])
def test_explicit_tokenizer_profile_precedes_local_base(
    data: tuple[str, Path, Any],
    reader_probe: str,
    boundary: str,
    tmp_path: Path,
) -> None:
    key, source, _oracle = data
    base = tmp_path / "local-base"
    base.mkdir()
    base_profile = THINKING if key == BASE else BASE
    (base / "tokenizer_config.json").write_text(json.dumps({PROFILE_KEY: base_profile}))
    renderer._get_hf_tokenizer.cache_clear()
    try:
        actual = (
            renderer.get_tokenizer(str(source), base_model=str(base))
            if boundary == "renderer"
            else recipes.load_tokenizer(str(source), base_model=str(base), local_files_only=True)
        )
        assert (actual.reader, actual.profile, actual.directory) == (
            reader_probe,
            key,
            source.resolve(),
        )
    finally:
        renderer._get_hf_tokenizer.cache_clear()


def test_generated_snapshots_match_sdk_source() -> None:
    public = Path(__file__).resolve().parents[4]
    sdk = public / "python-sdk/src/fireworks/training/sdk"
    if not sdk.is_dir():
        # The external Cookbook distribution has no sibling SDK source checkout.
        return
    for source, target, identity in [
        ("kimi_k2_identity.py", "kimi_k2_identity.py", True),
        ("kimi_k2_tokenizer.py", "_kimi_k2_tokenizer_snapshot.py", False),
    ]:
        expected = generate_k2_snapshot_text((sdk / source).read_text(), identity=identity)
        folder = "cookbook/training" if identity else "cookbook/training/utils"
        assert (public / folder / target).read_text() == expected
