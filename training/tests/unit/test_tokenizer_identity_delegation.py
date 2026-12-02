"""Cookbook keeps its tokenizer identity import surface."""

from fireworks.training.sdk import tokenizer_identity as sdk_identity

from training import tokenizer_identity as identity

_PUBLIC = (
    "DEEPSEEK_V4_MODEL_TYPE",
    "DEEPSEEK_V4_REPOSITORIES",
    "DEEPSEEK_V4_TOKENIZER_JSON_SHA256",
    "DEEPSEEK_V41_MODEL_RE",
    "DEEPSEEK_V41_TOKENIZER_JSON_SHA256",
    "is_code_free_model_name",
    "is_deepseek_v4_model_name",
    "is_deepseek_v4_tokenizer_source",
    "requires_code_free_tokenizer_loading",
    "is_standard_tokenizer_model_name",
    "is_standard_tokenizer_renderer_name",
    "is_minimax_m2_model_name",
    "is_minimax_m2_tokenizer_source",
)


def test_cookbook_reexports_sdk_policy() -> None:
    for name in _PUBLIC:
        assert getattr(identity, name) is getattr(sdk_identity, name)
