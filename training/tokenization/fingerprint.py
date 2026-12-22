"""Stable fingerprints of fast tokenizer artifacts."""

import hashlib
import json
from typing import Any


def tokenizer_fingerprint(tokenizer: Any) -> str:
    """Hash the full backend, chat template and special tokens for certification."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if not callable(getattr(backend, "to_str", None)):
        raise ValueError("Tokenizer fingerprint requires a fast tokenizer with a serializable backend")
    contract = {
        "backend": json.loads(backend.to_str()),
        "chat_template": getattr(tokenizer, "chat_template", None),
        "special_tokens_map": tokenizer.special_tokens_map,
    }
    encoded = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()
