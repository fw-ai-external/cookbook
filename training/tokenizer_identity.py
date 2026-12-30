"""Cookbook entry points for the SDK's tokenizer identity policy."""

from fireworks.training.sdk.tokenizer_identity import (
    DEEPSEEK_V41_MODEL_RE,
    DEEPSEEK_V41_TOKENIZER_JSON_SHA256,
    DEEPSEEK_V4_MODEL_TYPE,
    DEEPSEEK_V4_REPOSITORIES,
    DEEPSEEK_V4_TOKENIZER_JSON_SHA256,
    KIMI_K31_MODEL_NAMES,
    KIMI_K31_MODEL_TYPE,
    KIMI_K31_REPOSITORY,
    KIMI_K3_K31_MODEL_NAMES,
    KIMI_K3_K31_MODEL_TYPES,
    KIMI_K3_K31_REPOSITORIES,
    KIMI_K3_K31_TIKTOKEN_MODEL_SHA256,
    KIMI_K3_K31_TOKENIZER_CONFIG_SHA256,
    KIMI_K3_MODEL_NAMES,
    KIMI_K3_MODEL_TYPE,
    KIMI_K3_REPOSITORY,
    is_code_free_model_name,
    is_deepseek_v4_model_name,
    is_deepseek_v4_tokenizer_source,
    is_glm5_model_name,
    is_kimi_k3_k31_model_name,
    is_kimi_k3_k31_tokenizer_source,
    is_minimax_m2_model_name,
    is_minimax_m2_tokenizer_source,
    is_standard_tokenizer_model_name,
    is_standard_tokenizer_renderer_name,
    requires_code_free_tokenizer_loading,
)

TOKENIZER_IDENTITY_BACKEND = "sdk"

_COOKBOOK_CODE_FREE_RENDERER_NAMES = frozenset(
    {
        "deepseek_v41_low",
        "deepseek_v41_high",
        "deepseek_v41_max",
    }
)


def is_code_free_renderer_name(renderer_name: str | None) -> bool:
    """Restrictive selected renderer context, including cookbook-only aliases."""
    if is_code_free_model_name(renderer_name):
        return True
    if not renderer_name:
        return False
    return renderer_name.strip().rstrip("/").lower() in _COOKBOOK_CODE_FREE_RENDERER_NAMES


__all__ = [
    "DEEPSEEK_V41_MODEL_RE",
    "DEEPSEEK_V41_TOKENIZER_JSON_SHA256",
    "DEEPSEEK_V4_MODEL_TYPE",
    "DEEPSEEK_V4_REPOSITORIES",
    "DEEPSEEK_V4_TOKENIZER_JSON_SHA256",
    "KIMI_K31_MODEL_NAMES",
    "KIMI_K31_MODEL_TYPE",
    "KIMI_K31_REPOSITORY",
    "KIMI_K3_K31_MODEL_NAMES",
    "KIMI_K3_K31_MODEL_TYPES",
    "KIMI_K3_K31_REPOSITORIES",
    "KIMI_K3_K31_TIKTOKEN_MODEL_SHA256",
    "KIMI_K3_K31_TOKENIZER_CONFIG_SHA256",
    "KIMI_K3_MODEL_NAMES",
    "KIMI_K3_MODEL_TYPE",
    "KIMI_K3_REPOSITORY",
    "TOKENIZER_IDENTITY_BACKEND",
    "is_code_free_model_name",
    "is_code_free_renderer_name",
    "is_deepseek_v4_model_name",
    "is_deepseek_v4_tokenizer_source",
    "is_glm5_model_name",
    "is_kimi_k3_k31_model_name",
    "is_kimi_k3_k31_tokenizer_source",
    "is_minimax_m2_model_name",
    "is_minimax_m2_tokenizer_source",
    "is_standard_tokenizer_model_name",
    "is_standard_tokenizer_renderer_name",
    "requires_code_free_tokenizer_loading",
]
