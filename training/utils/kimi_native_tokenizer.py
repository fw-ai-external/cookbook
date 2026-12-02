"""Cookbook entry points for the SDK's hash-pinned Kimi K3/K3.1 tokenizer."""

from fireworks.training.sdk.kimi_native_tokenizer import (
    KIMI_BASE_VOCAB_SIZE,
    KIMI_K3_PROFILE,
    KIMI_K3_REPOSITORY,
    KIMI_K3_REVISION,
    KIMI_K3_SOURCE_SHA256,
    KIMI_K31_PROFILE,
    KIMI_K31_REPOSITORY,
    KIMI_K31_REVISION,
    KIMI_K31_SOURCE_SHA256,
    KIMI_K3_K31_PAT_STR,
    KIMI_NUM_RESERVED_SPECIAL_TOKENS,
    build_fast_tokenizer,
    load_native_tokenizer,
    special_tokens,
    verify_source_dir,
)

KIMI_NATIVE_TOKENIZER_BACKEND = "sdk"


__all__ = [
    "KIMI_BASE_VOCAB_SIZE",
    "KIMI_K3_PROFILE",
    "KIMI_K3_REPOSITORY",
    "KIMI_K3_REVISION",
    "KIMI_K3_SOURCE_SHA256",
    "KIMI_K31_PROFILE",
    "KIMI_K31_REPOSITORY",
    "KIMI_K31_REVISION",
    "KIMI_K31_SOURCE_SHA256",
    "KIMI_K3_K31_PAT_STR",
    "KIMI_NATIVE_TOKENIZER_BACKEND",
    "KIMI_NUM_RESERVED_SPECIAL_TOKENS",
    "build_fast_tokenizer",
    "load_native_tokenizer",
    "special_tokens",
    "verify_source_dir",
]
