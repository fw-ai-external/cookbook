"""Harness-neutral TITO integration for Harbor environments and trials."""


def resolve_tokenizer_revision(tokenizer_model: str, revision: str | None = None) -> str | None:
    """Use the tokenizer revision certified for the TITO sidecar unless explicitly pinned."""
    if not revision and tokenizer_model.casefold() == "zai-org/glm-5.4":
        # glm-5.4-preserved@e123c583-full-history-v1 in training.renderer.tito.glm54
        return "e123c583d8cea643b7fec941d9b4b925a4ca4c2b"
    if not revision and tokenizer_model == "Qwen/Qwen3.8-27B":
        # qwen3.8-27b-preserved@1d4bf0f2-v2 in training.renderer.tito.registry
        return "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    return revision
