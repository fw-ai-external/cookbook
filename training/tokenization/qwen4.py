"""Build the pinned Qwen4 fast tokenizer for training and TITO from data files only.

Run ``python -m training.tokenization.qwen4 <out-dir> [--source <checkpoint-dir>]``
and pass the output directory as ``--tokenizer-model`` with an explicit Qwen4 renderer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from training.model_defaults import QWEN4_REVISION, QWEN4_TOKENIZER
from training.tokenization.contracts import QWEN4_CONTRACT_SHA256, QWEN4_FIRST_SPECIAL_ID
from training.tokenization.fingerprint import tokenizer_fingerprint

# The pinned tokenizer reserves IDs beyond the last named token in the config.
_VOCAB_SIZE = 248_320
_PROCESSOR_SHA256 = "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b"
_VOCAB_SHA256 = "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"
_CONFIG_SHA256 = "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15"
_SOURCE_SHA256 = {"tiktoken.model": _VOCAB_SHA256, "tokenizer_config.json": _CONFIG_SHA256}


def _download_source() -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            QWEN4_TOKENIZER,
            revision=QWEN4_REVISION,
            allow_patterns=[*_SOURCE_SHA256, "preprocessor_config.json"],
        )
    )


def build_fast_tokenizer(source_dir: Path | None = None) -> Any:
    """Preserve every ID, including unnamed slots between named control tokens."""
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import TikTokenConverter

    source_dir = source_dir or _download_source()
    for name, expected in _SOURCE_SHA256.items():
        if hashlib.sha256((source_dir / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Qwen4 {name} does not match the pinned revision")

    config = json.loads((source_dir / "tokenizer_config.json").read_bytes())
    named = {int(i): token["content"] for i, token in config["added_tokens_decoder"].items()}
    specials = [named.get(i, f"<|reserved_token_{i}|>") for i in range(QWEN4_FIRST_SPECIAL_ID, _VOCAB_SIZE)]
    backend = TikTokenConverter(
        vocab_file=str(source_dir / "tiktoken.model"),
        pattern=config["pretokenize_regex"],
        extra_special_tokens=specials,
    ).converted()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=config["eos_token"],
        pad_token=config["pad_token"],
        model_max_length=config["model_max_length"],
        clean_up_tokenization_spaces=False,
    )
    if tokenizer_fingerprint(tokenizer) != QWEN4_CONTRACT_SHA256:
        raise ValueError("Converted Qwen4 tokenizer does not match the TITO certification")
    return tokenizer


def write_bundle(out_dir: Path, *, source_dir: Path | None = None) -> None:
    """Write a portable fast tokenizer and any pinned vision metadata."""
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError("output directory must be empty")
    source = source_dir or _download_source()
    processor = source / "preprocessor_config.json"
    config = processor.read_bytes() if processor.is_file() else None
    if config is not None and hashlib.sha256(config).hexdigest() != _PROCESSOR_SHA256:
        raise ValueError("Qwen4 preprocessor_config.json does not match the pinned revision")
    build_fast_tokenizer(source).save_pretrained(out_dir)
    if config is not None:
        (out_dir / processor.name).write_bytes(config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--source", type=Path, help="local Qwen4 checkpoint directory")
    args = parser.parse_args()
    try:
        write_bundle(args.out_dir, source_dir=args.source)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
