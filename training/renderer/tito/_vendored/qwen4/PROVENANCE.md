# Qwen4 chat encoder

The pure Python chat encoder comes from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py)
at revision `c93e56b88723044caa5fb44d752795e41f7a0cc8` under the Apache License 2.0
(see `LICENSE`). The original SHA-256 of `encoding_qwen4.py` is
`65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7`.
Both files have normalized line endings and trailing whitespace.

The encoder uses only the Python standard library. It builds text segments and
delegates tokenization to the supplied tokenizer. The TITO sidecar uses this
reviewed package source and the certified fast tokenizer built by
`training.tokenization.qwen4`. When updating the revision, recheck the upstream license,
source hashes and imports and rerun the native tokenizer parity tests.
