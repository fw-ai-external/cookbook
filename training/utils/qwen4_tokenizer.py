"""Compatibility entry point for ``training.tokenization.qwen4``."""

from training.tokenization.qwen4 import build_fast_tokenizer, main, write_bundle

__all__ = ["build_fast_tokenizer", "main", "write_bundle"]

if __name__ == "__main__":
    main()
