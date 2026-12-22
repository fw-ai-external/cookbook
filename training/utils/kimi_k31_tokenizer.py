"""Compatibility entry point for ``training.tokenization.kimi_k31``."""

from training.tokenization.kimi_k31 import (
    KIMI_K31_BASE_VOCAB_SIZE,
    KIMI_K31_NUM_RESERVED_SPECIAL_TOKENS,
    KIMI_K31_PAT_STR,
    KIMI_K31_REPOSITORY,
    KIMI_K31_REVISION,
    KIMI_K31_SOURCE_SHA256,
    _main,
    build_fast_tokenizer,
    download_source,
    special_tokens,
    verify_source_dir,
    write_bundle,
)

__all__ = [
    "KIMI_K31_BASE_VOCAB_SIZE",
    "KIMI_K31_NUM_RESERVED_SPECIAL_TOKENS",
    "KIMI_K31_PAT_STR",
    "KIMI_K31_REPOSITORY",
    "KIMI_K31_REVISION",
    "KIMI_K31_SOURCE_SHA256",
    "build_fast_tokenizer",
    "download_source",
    "special_tokens",
    "verify_source_dir",
    "write_bundle",
]

if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv[1:]))
