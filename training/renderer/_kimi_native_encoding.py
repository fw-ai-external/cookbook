"""Shared native encoding adapter for the Kimi K3/K3.1 renderers.

The reviewed code-free tokenizer is the fast bundle built by
``fireworks.training.sdk.kimi.k3``; this module reproduces the
checkpoint ``TikTokenTokenizer`` encode contract (``_encode_text_piece`` /
``_encode_chat_segments``) on that bundle, including its chunking, so renderer
token ids are identical whether the supplied tokenizer is the native bundle
or the legacy remote-code checkpoint tokenizer.

Two private backend copies are made per adapter: one matches special tokens
in the input text, one encodes them as ordinary text. Separate instances keep
``encode_special_tokens`` from being toggled on a tokenizer that other
threads may share.
"""

from __future__ import annotations

from typing import Any

from fireworks.training.sdk.kimi.encoding import iter_chunks


class KimiEncodingAdapter:
    """The checkpoint tokenizer's encode contract on reviewed installed code.

    A tokenizer with a ``backend_tokenizer`` (the native fast bundle) encodes
    through the private backend copies; a legacy checkpoint tokenizer keeps
    its own ``_encode_text_piece`` so deliberately loaded remote-code
    tokenizers behave exactly as before. Anything else is rejected.
    """

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and hasattr(backend, "to_str"):
            from training.tokenization.segmented import SegmentedFastTokenizer

            self._segments = SegmentedFastTokenizer(tokenizer)
        elif callable(getattr(tokenizer, "_encode_text_piece", None)):
            self._segments = None
        else:
            raise TypeError(
                "Kimi K3/K3.1 rendering needs the native fast tokenizer bundle "
                "(fireworks.training.sdk.kimi.k3) or the checkpoint "
                "TikTokenTokenizer; got " + type(tokenizer).__name__
            )

    @property
    def is_native(self) -> bool:
        """Whether encoding goes through the reviewed fast backend copies."""
        return self._segments is not None

    def encode_piece(self, text: str, *, allow_special_tokens: bool) -> list[int]:
        """``TikTokenTokenizer._encode_text_piece`` with identical chunking."""
        if self._segments is None:
            return list(self._tokenizer._encode_text_piece(text, allow_special_tokens=allow_special_tokens))
        tokens: list[int] = []
        for piece in iter_chunks(text):
            tokens.extend(self._segments.tokenize_segment(piece, allow_special=allow_special_tokens))
        return [int(token) for token in tokens]

    def encode_chat_segments(self, segments: list[Any]) -> list[int]:
        """``TikTokenTokenizer._encode_chat_segments``: per-segment encode."""
        tokens: list[int] = []
        for segment in segments:
            tokens.extend(
                self.encode_piece(
                    segment.text,
                    allow_special_tokens=bool(segment.allow_special),
                )
            )
        return tokens


__all__ = ["KimiEncodingAdapter"]
