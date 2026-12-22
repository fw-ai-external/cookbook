"""Pinned tokenizer data shared by builders and lightweight runtimes."""

# The pinned vocabulary places control IDs after all ordinary BPE entries.
QWEN4_FIRST_SPECIAL_ID = 248_044
QWEN4_CONTRACT_SHA256 = "c556935673a34aff542d3a20dd2d5e4963d03bda3e78a786937540e8b7407176"

KIMI_K31_REPOSITORY = "moonshotai/Kimi-K3.1-Pro"
KIMI_K31_REVISION = "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e"
# The checkpoint ships tiktoken files, not ``tokenizer.json``. This is the
# fingerprint of the fast tokenizer written by
#   python -m training.tokenization.kimi_k31 <out-dir>
KIMI_K31_CONTRACT_SHA256 = "d9fba60895365d367afbee1f75616fbdfc98fb23e5ec6ba24a83a78bac745f26"
