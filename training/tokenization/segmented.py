"""Segment encoding shared by training renderers and the lightweight TITO runtime."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import Any


class SegmentedFastTokenizer:
    """Encode a protocol segment or literal text without changing a shared tokenizer.

    The caller owns the model's segment boundaries, including any long-text
    chunking. Padding and truncation belong to the complete example.
    """

    def __init__(self, tokenizer: Any) -> None:
        from tokenizers import Tokenizer

        backend = getattr(tokenizer, "backend_tokenizer", None)
        if not callable(getattr(backend, "to_str", None)):
            raise ValueError("Segment encoding requires a serializable fast tokenizer")
        self._tokenizer = tokenizer
        serialized = backend.to_str()
        self._control = Tokenizer.from_str(serialized)
        self._text = Tokenizer.from_str(serialized)
        for private in (self._control, self._text):
            private.no_padding()
            private.no_truncation()
        # True treats the spelling of a special token as ordinary input.
        self._control.encode_special_tokens = False
        self._text.encode_special_tokens = True

    def __reduce__(self) -> tuple:
        # Tokenizers does not preserve encode_special_tokens across pickling.
        return type(self), (self._tokenizer,)

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        backend = self._control if allow_special else self._text
        return backend.encode(text, add_special_tokens=False).ids

    def decode(self, token_ids: int | Sequence[int], *, skip_special_tokens: bool = False) -> str:
        ids = [int(token_ids)] if isinstance(token_ids, Integral) else [int(i) for i in token_ids]
        return self._control.decode(ids, skip_special_tokens=skip_special_tokens)
