"""Build the fast tokenizer that the ``kimi_k32_flash`` TITO renderer certifies.

Kimi K3.2 Flash ships the shared Kimi tiktoken vocabulary (``tiktoken.model``)
behind a remote-code ``KimiK32FlashTokenizer`` and no ``tokenizer.json``. TITO
needs a serializable fast tokenizer, so this module converts the verified
tiktoken files into an id-identical ``tokenizer.json`` tagged with the
``kimi_k32_flash`` chat profile. Pass the output directory as
``--tokenizer-model`` together with ``--renderer-name kimi_k32_flash``.

Only data files are read. ``tokenization_kimi_k32_flash.py`` is provenance
evidence: it is hash-checked when present and never imported.

Usage::

    python -m training.tokenization.kimi_k32_flash <out-dir> [--source <checkpoint-dir>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fireworks.training.sdk.kimi import k3 as _native

from training.tokenization.contracts import (
    KIMI_K32_FLASH_CONTRACT_SHA256,
    KIMI_K32_FLASH_REPOSITORY,
    KIMI_K32_FLASH_REVISION,
)
from training.tokenization.fingerprint import tokenizer_fingerprint

_VOCAB_FILE = "tiktoken.model"
_CONFIG_FILE = "tokenizer_config.json"
_PROVENANCE_FILE = "tokenization_kimi_k32_flash.py"
_LEGACY_PROVENANCE_FILE = "tokenization_kimi.py"

_VOCAB_SHA256 = "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103"
_PROVENANCE_SHA256 = "a360a9c8c03087c13718c661f4e954579a30aeccab38ebb46bf0ecc46ee0a857"

KIMI_K32_FLASH_PROFILE = getattr(_native, "KIMI_K32_FLASH_PROFILE", "kimi_k32_flash")
KIMI_K32_FLASH_SOURCE_SHA256: dict[str, str] = dict(
    getattr(
        _native,
        "KIMI_K32_FLASH_SOURCE_SHA256",
        {
            _VOCAB_FILE: _VOCAB_SHA256,
            _PROVENANCE_FILE: _PROVENANCE_SHA256,
        },
    )
)
KIMI_K32_FLASH_PAT_STR = _native.KIMI_K3_K31_PAT_STR
KIMI_K32_FLASH_NUM_RESERVED_SPECIAL_TOKENS = _native.KIMI_NUM_RESERVED_SPECIAL_TOKENS
KIMI_K32_FLASH_BASE_VOCAB_SIZE = _native.KIMI_BASE_VOCAB_SIZE

_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "added_tokens_decoder",
        "additional_special_tokens",
        "auto_map",
        "bos_token",
        "clean_up_tokenization_spaces",
        "eos_token",
        "extra_special_tokens",
        "model_max_length",
        "pad_token",
        "tokenizer_class",
        "unk_token",
    }
)
_SPECIAL_TOKEN_CONTENTS = {
    "163584": ("[BOS]", True),
    "163585": ("[EOS]", True),
    "163586": ("<|end_of_msg|>", True),
    "163587": ("<|open|>", False),
    "163588": ("<|close|>", False),
    "163589": ("<|sep|>", False),
    "163590": ("[start_header_id]", True),
    "163591": ("[end_header_id]", True),
    "163593": ("[EOT]", True),
    "163602": ("<|media_begin|>", True),
    "163603": ("<|media_content|>", True),
    "163604": ("<|media_end|>", True),
    "163605": ("<|media_pad|>", True),
    "163649": ("<osagent_mode>", True),
    "163838": ("[UNK]", True),
    "163839": ("[PAD]", True),
}
_EXPECTED_ADDED_TOKENS_DECODER = {
    token_id: {
        "content": content,
        "lstrip": False,
        "normalized": False,
        "rstrip": False,
        "single_word": False,
        "special": special,
    }
    for token_id, (content, special) in _SPECIAL_TOKEN_CONTENTS.items()
}
_EXPECTED_ADDITIONAL_SPECIAL_TOKENS = [
    "<|end_of_msg|>",
    "[start_header_id]",
    "[end_header_id]",
    "[EOT]",
    "<|media_begin|>",
    "<|media_content|>",
    "<|media_end|>",
    "<|media_pad|>",
    "<osagent_mode>",
]


def _sdk_supports_k32_flash() -> bool:
    return KIMI_K32_FLASH_PROFILE in getattr(_native, "KIMI_SOURCE_SHA256_BY_PROFILE", {})


def _is_valid_k32_flash_config(config: Any) -> bool:
    if not isinstance(config, dict) or not set(config).issubset(_ALLOWED_CONFIG_KEYS):
        return False
    model_max_length = config.get("model_max_length", 0)
    return (
        config.get("tokenizer_class") == "KimiK32FlashTokenizer"
        and config.get("auto_map") == {"AutoTokenizer": ["tokenization_kimi_k32_flash.KimiK32FlashTokenizer", None]}
        and config.get("bos_token") == "[BOS]"
        and config.get("eos_token") == "[EOS]"
        and config.get("unk_token") == "[UNK]"
        and config.get("pad_token") == "[PAD]"
        and config.get("clean_up_tokenization_spaces") is False
        and config.get("added_tokens_decoder") == _EXPECTED_ADDED_TOKENS_DECODER
        and config.get("additional_special_tokens") == _EXPECTED_ADDITIONAL_SPECIAL_TOKENS
        and config.get("extra_special_tokens", {}) == {}
        and type(model_max_length) is int
        and model_max_length > 0
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_source() -> Path:
    """Fetch the tokenizer source files and return their directory."""
    # lazy: Hugging Face access is needed only when no local checkpoint is given.
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=KIMI_K32_FLASH_REPOSITORY,
            revision=KIMI_K32_FLASH_REVISION,
            allow_patterns=[_VOCAB_FILE, _CONFIG_FILE, _PROVENANCE_FILE],
        )
    )


def verify_source_dir(source_dir: str | Path) -> Path:
    """Fail closed unless every required data file is present and verified."""
    root = Path(source_dir)
    if _sdk_supports_k32_flash():
        _native.verify_source_dir(root, profile=KIMI_K32_FLASH_PROFILE)
        return root

    problems: list[str] = []
    vocab_path = root / _VOCAB_FILE
    if not vocab_path.is_file():
        problems.append(f"{_VOCAB_FILE}: missing")
    elif _sha256(vocab_path) != _VOCAB_SHA256:
        problems.append(f"{_VOCAB_FILE}: sha256 {_sha256(vocab_path)} != {_VOCAB_SHA256}")

    config_path = root / _CONFIG_FILE
    if not config_path.is_file():
        problems.append(f"{_CONFIG_FILE}: missing")
    else:
        try:
            parsed_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            problems.append(f"{_CONFIG_FILE}: invalid JSON ({exc})")
        else:
            if not _is_valid_k32_flash_config(parsed_cfg):
                problems.append(f"{_CONFIG_FILE}: does not match reviewed Kimi K3.2 Flash tokenizer schema")

    prov_path = root / _PROVENANCE_FILE
    if prov_path.is_file() and _sha256(prov_path) != _PROVENANCE_SHA256:
        problems.append(f"{_PROVENANCE_FILE}: sha256 {_sha256(prov_path)} != {_PROVENANCE_SHA256}")
    if (root / _LEGACY_PROVENANCE_FILE).is_file():
        problems.append(f"{_LEGACY_PROVENANCE_FILE}: unexpected file for {KIMI_K32_FLASH_PROFILE}")

    if problems:
        raise ValueError(
            "Kimi K3.2 Flash tokenizer sources do not match the reviewed pins: " + ", ".join(problems)
        )
    return root


def special_tokens(source_dir: str | Path) -> list[tuple[str, int]]:
    """Every special token in id order, named as ``KimiK32FlashTokenizer`` names them."""
    return _native.special_tokens(verify_source_dir(source_dir))


def build_fast_tokenizer(source_dir: str | Path) -> Any:
    """Convert the verified tiktoken vocabulary into an id-identical fast tokenizer."""
    root = verify_source_dir(source_dir)
    if _sdk_supports_k32_flash():
        return _native.build_fast_tokenizer(root, profile=KIMI_K32_FLASH_PROFILE)

    # lazy: standalone compatibility path for minimum supported SDK versions.
    from tokenizers import AddedToken
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import TikTokenConverter

    backend = TikTokenConverter(
        vocab_file=str(root / _VOCAB_FILE),
        pattern=KIMI_K32_FLASH_PAT_STR,
        additional_special_tokens=[],
    ).converted()
    if backend.get_vocab_size() != KIMI_K32_FLASH_BASE_VOCAB_SIZE:
        raise ValueError(
            f"Kimi K3.2 Flash base vocabulary has {backend.get_vocab_size()} tokens, "
            f"expected {KIMI_K32_FLASH_BASE_VOCAB_SIZE}"
        )
    ordered = _native.special_tokens(root)
    backend.add_special_tokens([AddedToken(name, special=True, normalized=False) for name, _ in ordered])
    for name, token_id in ordered:
        if backend.token_to_id(name) != token_id:
            raise ValueError(f"special token {name!r} landed at {backend.token_to_id(name)}, expected {token_id}")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
        clean_up_tokenization_spaces=False,
    )
    tokenizer.name_or_path = str(root)
    tokenizer.chat_template = None
    tokenizer.init_kwargs["kimi_native_profile"] = KIMI_K32_FLASH_PROFILE
    tokenizer.init_kwargs.pop("auto_map", None)
    if tokenizer_fingerprint(tokenizer) != KIMI_K32_FLASH_CONTRACT_SHA256:
        raise ValueError("Converted Kimi K3.2 Flash tokenizer does not match the TITO certification")
    return tokenizer


def _reload_saved_bundle(bundle_dir: Path) -> Any:
    if _sdk_supports_k32_flash():
        return _native.load_native_tokenizer(str(bundle_dir))
    # lazy: reload saved fast bundle verbatim on minimum supported SDK versions.
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    reloaded = TokenizersBackend.from_pretrained(str(bundle_dir), local_files_only=True, trust_remote_code=False)
    reloaded.chat_template = None
    return reloaded


def write_bundle(out_dir: str | Path, *, source_dir: str | Path | None = None) -> str:
    """Write the fast tokenizer to ``out_dir`` and return its fingerprint."""
    root = verify_source_dir(source_dir if source_dir is not None else download_source())
    destination = Path(out_dir)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"output directory is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    build_fast_tokenizer(root).save_pretrained(str(destination))
    fingerprint = tokenizer_fingerprint(_reload_saved_bundle(destination))
    if fingerprint != KIMI_K32_FLASH_CONTRACT_SHA256:
        raise ValueError("Saved Kimi K3.2 Flash bundle does not match the TITO certification")
    return fingerprint


def _main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Build the Kimi K3.2 Flash fast tokenizer for TITO.")
    parser.add_argument("out_dir", help="empty directory to write tokenizer.json into")
    parser.add_argument(
        "--source",
        default=None,
        help=f"local checkpoint directory; default downloads {KIMI_K32_FLASH_REPOSITORY}",
    )
    args = parser.parse_args(argv)
    print(write_bundle(args.out_dir, source_dir=args.source))
    return 0


__all__ = [
    "KIMI_K32_FLASH_PAT_STR",
    "KIMI_K32_FLASH_PROFILE",
    "KIMI_K32_FLASH_SOURCE_SHA256",
    "build_fast_tokenizer",
    "download_source",
    "special_tokens",
    "verify_source_dir",
    "write_bundle",
]


if __name__ == "__main__":  # pragma: no cover
    # lazy: CLI entry point only.
    import sys

    raise SystemExit(_main(sys.argv[1:]))
