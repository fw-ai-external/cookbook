# Implementing a new renderer

A renderer translates a list of `Message` objects into a flat token
sequence the trainer optimizes against. It owns the chat template, the
stop tokens, and the loss-weight assignment. The cookbook's
`training.renderer.Renderer` base class is the contract; the
concrete renderers live in `training/renderer/`.

Use this reference when adding support for a new model family, or when a PR
touches a renderer's chat template, stop semantics, or weight masking. Always
pair it with [renderer verification](renderer-verification.md), which is the
validation half of the loop.

For Qwen4-35B-A3B, [build the fast tokenizer](../../../training/renderer/README.md#qwen4-text-rl)
and use it for training and TITO. Set the renderer explicitly to `qwen4`
for text. Existing recipes using the native Python tokenizer still require
the `qwen4` extra. Compare token IDs before decoding because literal markers
and control tokens can decode to identical strings.
For image prompts use `qwen4_vl` for reasoning or `qwen4_vl_disable_thinking`
for an empty reasoning prefill. Each mode supports function tools. For text
and tool calls in the SDK sidecar, see [TITO](rl-agentic.md).

For GLM-5.4, use `glm54` with `zai-org/GLM-5.4` (or `glm54_low`,
`glm54_high`, `glm54_max` to pin reasoning effort). The renderer preserves
reasoning history by default and accepts still images in user and tool
messages. Image training requires a vision-enabled trainer. For text and
function tools in the SDK sidecar, use `glm54_preserve_thinking` (or
`glm54_preserve_thinking_<low|high|max>`) in `full_history` mode.

## 1. Contract — four methods

| Method | What it returns | When it's called |
|---|---|---|
| `build_generation_prompt(messages)` | Flat token list ending at the model's "your turn" point | Inference / probe prompt |
| `parse_response(text)` | Structured `Message` (assistant role + parsed tool calls) | When threading a gateway completion back into the renderer |
| `build_supervised_example(messages, train_on_what)` | `(token sequence, loss-weight tensor)` | SFT — this is the loss target |
| `get_stop_sequences()` | List of token-id sequences the gateway should stop on | Passed into `chat.completions.create(stop=...)` |

`Renderer` is exported by `training.renderer`. Subclass it and
implement the four methods. The base class provides chunk
abstractions (`bos`, `header`, `output`, `stop_overlap`,
`generation_suffix`) — let those carry your structure rather than
flattening tokens by hand.

## 2. Training-mechanics invariants

Check each token against its intended loss weight.

| Provenance | Weight should be |
|---|---|
| `prompt_hard_append` (BOS, header, generation prefix) | **0** |
| `native_generated` (model emitted this) | **1** when this turn is trainable |
| `trailing_hard_append` (renderer added after the model's emission) | **0** unless this is a sanctioned `stop_overlap` |

The one sanctioned exception: `stop_overlap` weight=1 when the model
is trained to emit a next-role tag as its stop signal (GLM5's pattern
— `<|user|>` weight=1 at the end of a trainable assistant turn so SFT
teaches the model when to stop).

## 3. Common shape decisions (with examples in the tree)

### Stop signal
- **EOS-stop** (Llama 3): model emits `<|eot_id|>`. Renderer's
  `get_stop_sequences()` returns `[<|eot_id|>]`. No trailing append.
- **Next-role-tag stop** (GLM5, Kimi K2.5): model emits content; the
  renderer hard-appends the next role tag (`<|user|>` /
  `<|observation|>`) with weight=1 as `stop_overlap` so SFT teaches
  the model that boundary. Stop sequences include those role tags.

Reference: `training/renderer/glm5.py:_append_output_chunks_with_weights`
(masks the leading `<think>` token to weight 0; emits the role-tag
stop_overlap with weight 1).

### Thinking modes

Thinking generation and thinking-history retention are independent axes. Do
not implement history retention as one shared renderer boolean. Managed
Training expresses it with `ThinkingTraceHistoryMode.INTERLEAVED` /
`PRESERVED`; the manual capability registry in
`training/renderer/thinking_trace.py` resolves that semantic mode to a
concrete renderer. `INTERLEAVED` matches inference terminology: reasoning may
be interleaved with tool calls inside one user turn, but it is removed across
user-turn boundaries. It is distinct from inference `disabled`, which removes
all prior reasoning, including same-turn tool trajectories. Models not
explicitly registered remain default-only.

The adapter must account for vendor flag polarity:

| Family | Official template switch | INTERLEAVED | PRESERVED |
|---|---|---|---|
| GLM 5.1/5.2 | `clear_thinking` | `true` | `false` |
| Qwen 3.6 | `preserve_thinking` | `false` | `true` |
| Kimi K2.6 | `preserve_thinking` | `false` | `true` |
| Nemotron-3 Nano / Super | `truncate_history_thinking` | `true` | `false` |
| Nemotron-3 Ultra | `truncate_history_thinking` | `true` | `false` |

Nano/Super wrap thinking as `<think>\n{t}\n</think>\n{content}`. Ultra wraps
as `<think>\n{t}</think>{content}` and maps `medium_effort` to
`{reasoning effort: efficient}` rather than Super's `low_effort` /
`{reasoning effort: low}`. Use `nemotron3_ultra_*` renderers for Ultra SFT.

Qwen 3.5 and Kimi K2.5 are INTERLEAVED-only; Kimi K2.7 Code is
PRESERVED-only.
`enable_thinking` / disable-thinking renderers are a separate concern and must
not be selected by the history-mode enum.

- **GLM5**: `<|assistant|><think>{reasoning}</think>{content}`. The
  `<think>` opening token is part of the generation prefix — hard-appended and
  masked out of loss. GLM 5.2 PRESERVED has the extension property. GLM 5.1
  PRESERVED does not, because an assistant without explicit reasoning changes
  its empty-think marker when it becomes historical.
- **Qwen 3.5/3.6 INTERLEAVED**: clear before the last real user query, not
  before the last assistant message. Keep the whole assistant → tool →
  assistant suffix.
- **Kimi K2.5/2.6 INTERLEAVED**: keep the current trailing assistant/tool
  trajectory; SFT unrolls only at user boundaries.
- **DeepSeek V3**: `<｜Assistant｜><think>` (thinking) or
  `<｜Assistant｜></think>` (non-thinking) prefilled deterministically.
- **Kimi K3**: no Jinja string and no checkpoint Python at runtime.
  `training.utils.tokenizers.load_tokenizer` converts the hash-pinned raw
  vocabulary with installed code, or reloads an already-built fast bundle.
  The SDK's message sampler uses the reviewed, packaged K3 XTML encoder;
  the Cookbook renderer uses its byte-identical vendored encoder.
  `kimi_k3` preserves reasoning in every assistant history turn and uses
  maximum effort. To match serverless requests that omit `reasoning_effort`,
  use `kimi_k3_no_effort`. It keeps thinking enabled and omits the effort message.
  `kimi_k3_disable_thinking` removes the thinking channel entirely. Use the
  public `moonshotai/Kimi-K3` tokenizer and pin revision
  `301be1b88c89c0d3a763da6301352cb8fe399e90` for reproducible training.
  An offline image (`HF_HUB_OFFLINE` set at process start) needs only
  `tiktoken.model` and `tokenizer_config.json` cached at the pinned revision;
  `tokenization_kimi.py` is optional and verified when present.
- **Kimi K3.1 Pro**: same XTML protocol and tokenizer class as K3 with a newer
  encoder (non-string tool arguments keep their JSON literal bytes; the same
  `low`/`high`/`max` tiers, with a `medium` request folded into `high`).
  `kimi_k31` is a thin adaptation of `kimi_k3`: load
  `moonshotai/Kimi-K3.1-Pro` through the same code-free loader (pin revision
  `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e`) exactly as for K3. Image token
  counts and prompts come from `KimiK31ImageTokenCounter`, which reads only
  `preprocessor_config.json` (as serving's `KimiK3VLTokenizer` does), so the
  checkpoint's processor Python is never loaded for either K3 or K3.1;
  an artifact without that config starts
  text-only and rejects image rows at render time. By default it emits no
  `thinking-effort` message, like serving without `reasoning_effort`;
  `kimi_k31_<low|high|max>` pin a tier and `kimi_k31_disable_thinking`
  drops the think channel. Dataset tool-call `arguments` strings reach the
  encoder byte-for-byte for this renderer. The fast-tokenizer bundle from
  `training.tokenization.kimi_k31` works with both the Cookbook renderer
  and TITO. Saving/reloading a native bundle preserves its K3 or K3.1 chat
  profile. Both profiles share vocabulary/image special-token IDs, but use
  distinct pinned chat encoders; do not substitute one encoder for the other.
- **Kimi K3.2 Flash**: shares K3.1's XTML framing, vocabulary/special-token IDs,
  literal tool-argument preservation, and tool-result reordering, with the
  hash-pinned `encoding_k32_flash.py` encoder (`moonshotai/Kimi-K3.2-Flash`,
  catalog model `accounts/fireworks/models/kimi-k3p2-flash`). Reasoning effort
  uses a continuous `1..100` integer scale instead of discrete tier strings:
  `kimi_k32_flash` defaults to `75` (matching Fireworks serving when
  `reasoning_effort` is omitted), `kimi_k32_flash_disable_thinking` disables
  thinking, and `kimi_k32_flash_<low|medium|high|xhigh|max>` pin the upstream
  tiers (`20`, `30`, `40`, `50`, `100`). Consecutive multipart text blocks are
  concatenated before BPE encoding. Cookbook training and TITO are currently
  text-only (user and tool images are rejected before batch submission; explicit
  `KimiK31ImageTokenCounter` injection remains available for inference prompt
  rendering). Build the fast bundle for TITO with
  `python -m training.tokenization.kimi_k32_flash <out-dir> [--source <checkpoint-dir>]`.

### Tool calls
- **GLM5** uses XML-ish: `<tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...</tool_call>`.
- Other model families use JSON blobs inside `<tool_call>{...}</tool_call>`.
- Always check the upstream HF chat template before inventing your own
  serialization. If a renderer preserves an intentional compatibility
  contract, document and track each public-HF difference in
  `training/tests/unit/renderer_expected_divergences.py`.

### Inkling 2 Small

Use `tokenizer_model="thinkingmachines/Inkling-2-Small"` and renderer
`inkling2` (default effort 0.9), or `inkling2_disable_thinking` (effort 0).
The adapter executes the published HF chat template; parity tests pin revision
`2ad1157016e1aac77b6ff1b770e7c05229403134`. Reasoning history is retained in
both modes, matching HF. There is no assistant generation prefix: typed
assistant headers and `<|content_model_end_sampling|>` carry SFT loss.
Tool arguments are parsed JSON objects before entering the template. The
cookbook normalizes its legacy `reasoning` field to `reasoning_content`; an
explicit `reasoning_content` value takes precedence, including an empty value.
Quoted protocol-marker spellings in names and payload text stay ordinary text,
as in the publisher's tml-renderers; only the template's framing becomes special
token IDs, so a message cannot open or close a block. This differs from HF's
tokenizer for those inputs. `content_invoke_tool_text` responses stay visible
text even when tools are available; only JSON tool blocks become tool calls.
These two edge cases are shared with the serving Inkling renderer.

Images in user and tool turns use one decoder token per 40-by-40 pixel cell,
rounding each dimension upward, with no resizing. Transparency is composited
onto Inkling's 8-pixel checkerboard before lossless PNG transport because the
trainer transport converts to RGB. Images above 25 million pixels are rejected
before decoding; transparency arithmetic uses bounded tiles to limit temporary
memory. HF's `<|unused_200054|>` (200054) becomes an `ImageChunk`;
token-in Fireworks sampling and serving image expansion use that same token.
`<|unused|>` (199998) remains text and is never expanded as an image. CPU parity is not live release qualification;
the private canary still needs text, tool, vision, and SFT smoke gates.

### Image sampling

For token-in RL sampling, expose the model's single image marker through
`image_placeholder_token_id`; resolve it from the tokenizer rather than fixing
its numeric ID. DeepSeek V4.1 uses `<｜deepseek_image｜>` for each image chunk.
Serving expands that marker into the full image span, including its boundaries,
so its renderer does not add `sampler_image_placeholder_affixes`.

Gemma 4 and its thinking variant accept images in user messages and in
tool results following an assistant tool call. In training, each image occupies
a begin token, an image chunk sized by the checkpoint processor, and an end
token. These positions count toward the context limit and receive zero loss.
Token-in sampling sends the image bytes with a single `<|image|>` marker.
The Gemma serving tokenizer inserts the boundaries when it expands the image.
Text-only rows can use a tokenizer-only checkpoint.

## 4. Implementation flow

1. **Skim a similar existing renderer** to scaffold. Pick the closest
   match by stop-signal convention (EOS vs next-role-tag) and
   thinking-mode handling.
2. **Match the upstream HF chat template byte-for-byte** for the prompt half,
   unless preserving an intentional compatibility contract. Document each
   deviation in the renderer and track public-HF parity differences in
   `training/tests/unit/renderer_expected_divergences.py`.
3. **Register the renderer** at module bottom:
   ```python
   from training.renderer import register_renderer
   register_renderer("my_model", _my_factory)
   ```
4. **Add a renderer matrix row (required).** Append a `RendererCase` for
   each registered name to `RENDERER_MATRIX` in
   `training/tests/unit/renderer_matrix.py`, with its tokenizer, capability
   flags, and any known HF divergences in `renderer_expected_divergences.py`.
   Renderer QA CI runs the shared parity, round-trip, and extension
   invariants on every row and fails a PR whose registered renderer has no
   row. When you change a renderer listed in `UNMATRIXED_RENDERERS`, add its
   row and remove it from that set. Put renderer-specific branches the shared
   scenarios cannot express in a focused test such as
   `training/tests/unit/test_renderer_hf_parity.py`.
5. **Exercise edge cases.** Include empty assistant messages, tool calls,
   long content and multiple turns in the parity and masking tests.

## 5. Common gotchas

- **`<think>` weighted at 1 when it's part of the generation prefix.**
  Mask it out (PR #400's fix on GLM5).
- **Trailing `\n` after a special token in the generation suffix.**
  MiniMax M2 had this bug; the renderer's prompt was one token longer
  than the gateway's. Currently `xfail` in
  `test_renderer_hf_parity.py`.
- **Tokenization divergence on the assistant tail.** Often a BPE
  round-trip artifact, not a renderer bug. Check by feeding assistant
  text back through the tokenizer and seeing if the same token IDs
  come out.
- **`stop_overlap` not in `get_stop_sequences()`.** If you teach the
  model to stop on `<|user|>` via `stop_overlap`, also include
  `<|user|>` in the inference stop list so the gateway actually stops
  there.
- **Multimodal content silently dropped.** Most cookbook renderers
  accept `messages[i].content` as either a string or a list of
  content parts; if you only handle strings, image / audio cases pass
  through tokenized as text.
- **Treating a Python template as "no template."** Kimi K3 has
  `chat_template=None` but overrides `apply_chat_template`; compare the
  renderer to that method instead of skipping parity or inventing Jinja.

## 6. See also

- [`renderer-verification.md`](renderer-verification.md) — how to validate the
  renderer against the upstream HF chat template.
- `training/renderer/glm5.py`, `training/renderer/minimax_m2.py`,
  `training/renderer/gemma4.py` — concrete implementations covering
  next-role-tag stop, EOS-stop, and multimodal respectively.
- `training/renderer/qwen2_5.py` — the Qwen2.5 whole-conversation renderer.
- `training.renderer.Renderer` — the abstract renderer class
  and the chunk types the audit table reports against.
