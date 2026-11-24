"""Load K2 with a matching installed SDK or the generated installed fallback."""

from __future__ import annotations

import importlib
from typing import Any

_SDK_MODULE = "fireworks.training.sdk.kimi_k2_tokenizer"
_CAPABILITY = "kimi-k2-json-and-typescript-tools/read-save-v1"


def _load_sdk_module() -> Any:
    try:
        return importlib.import_module(_SDK_MODULE)
    except ModuleNotFoundError as exc:
        requested, missing = _SDK_MODULE.split("."), (exc.name or "").split(".")
        if not missing or missing != requested[: len(missing)]:
            raise
        return None


def load_k2_tokenizer(
    source: str, *, revision: str | None = None, local_files_only: bool = False, profile: str | None = None
) -> Any:
    """Keep source Python inert even when the SDK predates the native reader."""
    module = _load_sdk_module()
    if module is None or getattr(module, "KIMI_K2_TOKENIZER_CAPABILITY", None) != _CAPABILITY:
        # lazy: older SDK installations need the generated installed implementation.
        from training.utils import _kimi_k2_tokenizer_snapshot as module
    return module.load_k2_tokenizer(source, revision=revision, local_files_only=local_files_only, profile=profile)
