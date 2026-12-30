# Training renderers

## Qwen4 text RL

For training and TITO, build the fast tokenizer once from the pinned
[Qwen4 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).
This reads data files only and does not require checkpoint Python or XGrammar.

```bash
python -m training.tokenization.qwen4 ./qwen4-fast
```

To build offline, add `--source /path/to/checkpoint`. The converter checks
the vocabulary, tokenizer configuration and any image processor configuration
against the pinned revision. Include `preprocessor_config.json` for images.
Set `deployment.tokenizer_model` to `./qwen4-fast` and select the renderer
explicitly. Choose `qwen4` for text.

Existing training recipes that use `Qwen/Qwen4-35B-A3B` directly still work.
That path uses the original Python tokenizer and requires the `qwen4` extra
for XGrammar. Use it only if you trust the checkpoint code.

The renderer uses native token IDs, preserves the tokenizer's default
reasoning effort and keeps prior thoughts. The prompt ends in `<think>`.
Only text after the closing control token reaches the answer grader.
The loss covers generated reasoning, the closing marker, the answer and
`<|im_end|>`. Use the deployment's native EOS handling. A text stop would
also truncate ordinary tokens spelling a literal `<|im_end|>`. For tools, use
`create_conversation_prefix_with_tools` and pass the same history to
`parse_response_with_messages` so string arguments such as `"007"` retain
their declared type.

For image turns choose `qwen4_vl` to keep reasoning, or
`qwen4_vl_disable_thinking` to prefill both thinking markers. Image patches
are prompt context. Neither image tokens nor prefilled markers receive loss.

### Qwen4 TITO

The SDK sidecar supports full-history text and function calls with all three
renderer names. Use the regular multimodal rollout path for images.

Pass `--tokenizer-model ./qwen4-fast` and the desired `--renderer-name`
to the recipe. Harbor packages the standard fast tokenizer and the reviewed
chat encoder. The sidecar checks the tokenizer fingerprint before serving.

## Beam

`reflection/Beam-1.0-501B-A23B` and its `-NVFP4` variant select the
registered `beam` renderer. The adapter calls the loaded tokenizer’s HF
`apply_chat_template`; it does not carry a second chat template. Its default
reasoning effort is the template’s 512, and it retains reasoning history.
Generation stops at `<|return|>`; assistant channel headers, reasoning, final
text, and the terminal token receive loss in assistant-targeted SFT.

The parity tests pin `reflection/Beam-1.0-501B-A23B-NVFP4` at revision
`f8ecac0e16045babf60156f6ba996a77fcb48cf9`, with `trust_remote_code=False`.
Use that repository and `tokenizer_revision` for reproducible training; the
adapter itself uses the tokenizer supplied by the job. A local tokenizer path
requires the explicit renderer name `beam`.

This adapter supports text/reasoning SFT and RL. Tool declarations, tool-call
messages, and multimodal content are rejected; generated tool calls are
reported as malformed. Tool rollouts require schema-aware XML argument parsing
and are outside this adapter’s current contract. Leading system/developer
instructions are combined by HF; customized training flags on those messages
must agree. Later system/developer messages are ignored, matching HF.

## Muse Glimmer

`meta-models/Muse-Glimmer-30B` uses the registered `muse_glimmer` renderer.
It mirrors the model's ATEM chat template at revision
`a4e59da52a7bc87ae7251dd5545c0dd437c44b68`, including synthetic-system
defaults, reasoning recipients, image placeholders, tool declarations, ATEM
calls/results, and the EOM/EOT state machine. The upstream template's symbolic
video branch is covered for parity, but cookbook training inputs reject video
parts because video preprocessing is not supported. Tool-call arguments must
be objects; raw JSON strings are rejected by the upstream template and renderer.

The renderer does not claim the sequence-extension property because appending
a consecutive assistant message changes a preceding terminal ATEM call from
`<|eot|>` to `<|eom|>`. Multi-turn SFT is therefore disaggregated into safe
per-user-turn examples. The shared renderer matrix pins HF token parity, while
`test_muse_glimmer_renderer.py` covers the template's individual branches.

## Qwen2.5 32B V1 compatibility

`Qwen/Qwen2.5-32B-Instruct` uses the dedicated `qwen2_5` renderer. It is
intentionally independent of the Qwen3 renderers and has no thinking-history
mode. The renderer preserves the imported Fireworks V1 contract: it renders
and tokenizes the whole conversation once because BPE tokens can cross message
boundaries. Text conversations and tool calls are supported; multipart content
is rejected because the V1 template rejects it.

Renderer QA loads the public `Qwen/Qwen2.5-32B-Instruct` tokenizer from HF
main, consistent with the other public-tokenizer matrix entries.

## Kimi K3

Use `kimi_k3` for maximum reasoning effort. Choose `kimi_k3_no_effort`
to match serverless chat requests that omit `reasoning_effort`. Thinking
stays enabled without an effort message. Use `kimi_k3_disable_thinking`
to disable thinking.

The release uses a Python chat template. The cookbook uses the vendored
XTML encoder and loads tokenizer data without running checkpoint Python.
The reviewed tokenizer/processor source is
`moonshotai/Kimi-K3` revision
`301be1b88c89c0d3a763da6301352cb8fe399e90`; training configs should use that
HF repository as `tokenizer_model` and may pin the revision through
`tokenizer_revision`.

For SFT, assistant output through `<|close|>message<|sep|>` is trainable and
the following `<|end_of_msg|>` history delimiter is retained with weight zero.
For RL, the missing Jinja string selects renderer-backed prompt tokens and the
same response parser/stop sequence. Vision inputs remain `ImageChunk` objects;
tests separately verify the symbolic placeholder, one-media-pad tokenizer
form, and expanded training sequence against the release image processor.

## Backward compatibility

Managed Training jobs may persist and reuse concrete renderer names across
retries and resumes. Consider existing jobs before changing or removing a
renderer registration or altering its rendering behavior. When corrected
semantics would change emitted tokens, register a new concrete name and point
the capability registry at it; leave the old name's implementation intact.

Only Managed Training may mark ``renderer_name_is_resolved=true``. Direct
cookbook renderer overrides leave it false so a simultaneously supplied
semantic thinking-history mode is validated rather than silently ignored.

## Source attribution

The baseline renderer code was adapted from Thinking Machines Lab’s
[Tinker-Cookbook](https://github.com/thinking-machines-lab/tinker-cookbook),
from the 0.4.3 source snapshot (SHA256
`15927af65c0e85f42161c4b4a03038ab5307981be16839b19003e075cb1826f5`),
with Fireworks extensions maintained here. The Apache-2.0 [license](LICENSE)
and source copyright notices are preserved. This package does not import or
depend on Tinker-Cookbook.
