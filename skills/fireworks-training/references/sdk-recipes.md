# Recipes — fork, don't reinvent

Each recipe is a single Python file in `training/recipes/` that wires the Training API SDK. Copy, edit the `Config` at the top, run.

| Task | File |
|------|------|
| SFT | `training/recipes/sft_loop.py` |
| DPO | `training/recipes/dpo_loop.py` |
| ORPO | `training/recipes/orpo_loop.py` |
| **RL (primary)** — write a rollout function; recipe owns the loop. Async by default; strict on-policy scheduling via `max_head_offpolicy_versions=0` | `training/recipes/async_rl_loop.py` — see [`rl-async.md`](rl-async.md) |
| Async RL on the shared serverless pool (experimental) | `training/recipes/experiment/async_rl_loop_serverless.py` — same rollout contract; serverless snapshot publication |
| RL (simpler, synchronous GRPO reference loop) | `training/recipes/rl_loop.py` |
| SAO / token-level PPO with a separate value-head critic (experimental; not validated for every model) | `training/recipes/experiment/ppo_value_head_loop.py` — runnable Qwen3-4B example in `training/examples/rl/experiment/sao/qwen3_4b_sao.py` |
| Information Gain-based Policy Optimization (IGPO) | `training/recipes/rl_loop.py` with `prepare_batch_fn=igpo.prepare_batch(gamma=...)` — strict on-policy; each run sets `metadata[TURN_SPANS]` and `metadata[ANSWER_TOKENS]`; multi-turn example in `training/examples/rl/multihop_qa/` |
| Distillation / OPD | `training/recipes/distillation_loop.py` — see [`sdk-distillation.md`](sdk-distillation.md) |
| SDFT | [Customer guide](../../../training/docs/sdft.md); maintained in the external Fireworks Tinker-Cookbook fork |

## Tokenizer recovery

Tokenize training inputs locally. For plain text, use the SDK's
`training_client.get_tokenizer()` with the appropriate `tokenizer_model`.
For chat data, use the model's renderer so the expected chat template and
special tokens are applied.

If mapping is missing or the specified tokenizer fails or mismatches, automatically
inspect the exact base model with SDK `models.get(model_id, account_id=account_id)`.
Resolve its `hugging_face_url` or authorized tokenizer artifacts; prefer the owner's
artifacts for custom models. Check vocabulary/special-token IDs and renderer
compatibility on a local sample, correct the config, and rerun preflight before
training. Treat authentication/download failures separately; never guess from a
model basename. If identity cannot be verified, report the missing repo/files/access.

SDK and Cookbook tokenizer loaders preserve a declared `fix_mistral_regex` flag,
including save/reload, on Transformers 5.0–5.3 via an installed compatibility backport;
do not remove the metadata flag or enable checkpoint Python to work around that error.
Removal task: delete `patch_duplicate_mistral_regex_kwarg` from both
`fireworks.training.sdk.tokenizer_compat` and `training.tokenizer_compat`, and remove
their call sites together, once both supported dependency minima are at least 5.4.

Renderer auto-selection uses exact registered model identifiers, not substrings
or folder names. A custom/local tokenizer directory without an unambiguous
data-based renderer decision needs an explicit `renderer_name`; renaming the
directory does not select a model family. Copying a familiar catalog basename
into another namespace does not establish the same identity.

An independently selected Qwen, MiniMax, Gemma, Nemotron, Muse Glimmer,
Muse Spark open or Beam base-model context
keeps tokenizer loading on installed code even with a tokenizer override or
remote-code opt-in. The SDK, recipe loader and renderer preserve this restriction;
a reviewed exact model ID or declared model type only restricts execution and does not certify arbitrary
artifacts as compatible. Pass the independently known `base_model` to Cookbook
loaders rather than trusting a mutable tokenizer directory's name.
MiniMax M2/M2.1/M2.5/M2.7 uses the serialized `tokenizer.json` pre-tokenizer and declared
BOS/EOS flags instead of rebuilding it through the GPT2 class declaration.
Opaque local directories use their exact `minimax_m2` config model type, not
their basename. Saving this installed generic reader omits stale checkpoint
`auto_map` pointers; token IDs and special-token behavior remain unchanged.
Other variants and multimodal processors require their own verification.
Muse/Beam use their installed generic tokenizer reader; this policy does not
change renderer identity, chat templates, model weights or processor support.
An unavailable tokenizer artifact remains unavailable; never enable checkpoint
Python to work around download or authentication errors.

### Kimi K2 tokenizer loading

The SDK training and sampling clients load Kimi K2 Base, Instruct, Instruct-0905,
Thinking, K2.5, K2.6 and K2.7-Code with the installed `fireworks.training.sdk.kimi_k2_tokenizer`
reader. The canonical Thinking SDK data revision remains
`612681931a8c906ddb349f8ad0f582cb552189cd`; the separately supported Cookbook
data revision is `a51ccc050d73dab088bf7b0e2dd9b30ae85a4e55`.
Only vocabulary, tokenizer configuration and chat-template data are downloaded.
Neither explicit model context nor a familiar local folder name permits
checkpoint Python execution. Local inputs must match the reviewed data or be
saved installed-reader bundles.

An independently selected tokenizer profile takes precedence over a different
local K2 base profile; base context still keeps unknown or foreign overrides
code-free. Integer sampler stop IDs preserve special tokens through the no-op
`decode(..., skip_special_tokens=False)` option. Callers can also explicitly
preserve literal whitespace with `clean_up_tokenization_spaces=False`, alone or
with that option. Dropping special tokens, enabling whitespace cleanup and
unknown decode options remain unsupported by this reader.

The installed reader preserves original raw chunk-first encoding and the
distinct inherited Hugging Face chat-tokenization boundary. Do not replace
these with Trainer's deliberate special-token-first encoding to make a
cross-component comparison pass. Thinking uses sorted JSON tool declarations.
K2.5/K2.6/K2.7-Code retain TypeScript tools and their distinct thinking/history
controls. K2.5/K2.6 preserve their existing data pins; K2.7-Code uses reviewed
revision `74797c9c62378b951a1f6fcf5c4631024e9b8bef`.

`save_pretrained` retains `tiktoken.model`, the `TikTokenTokenizer` declaration
and the inert original `auto_map`; it emits no checkpoint Python. Reload with
the installed reader. Generic `AutoTokenizer(..., trust_remote_code=False)`
rejects this representation; removing `auto_map` to make it load can silently
change reserved token IDs. The additive `fireworks_kimi_k2_profile` marker
selects installed code, not publisher provenance or model identity.

The Cookbook renderer and recipe loaders use the same installed profiles.
An older SDK uses the generated Cookbook fallback, not checkpoint Python;
transitive SDK import errors still propagate rather than silently changing
readers. Both Cookbook entrypoints retain Thinking's distinct Cookbook pin for
canonical Thinking sources. An independent tokenizer mirror keeps its caller
revision (or default branch); a Thinking base never supplies the mirror's revision
and cannot enable checkpoint Python.
Unknown K2 publisher variants are restricted to installed code but are not
assigned a reviewed profile from their names.

This tokenizer migration does not certify multimodal processors, serving
images or full-weight training for every K2 variant.

## "Reference loop" means these files

They are the canonical wiring of `FiretitanServiceClient` + `FiretitanTrainingClient` + `TrainingCheckpoints` + deployment sampler hotload. Do not rewrite — fork.

## What to fill in on `Config`

Always required on `Config` (with `trainer=TrainerConfig(...)`):

- `base_model` — `accounts/fireworks/models/<name>`
- `dataset` — path to JSONL
- `dataset_loading_mode` — optional, default `"stage"`. Leave this default for
  normal recipe runs. `"stream"` is for Fireworks-managed SFT/DPO jobs whose
  dataset is a `gs://` JSONL object or prefix and is validated/read by bounded
  GCS range reads instead of staging the payload onto the orchestrator disk.
  Stream mode does not support local paths, CMEK datasets, or
  `group_by_length`.
- `tokenizer_model` — HF model name or local tokenizer directory. Optional for
  unambiguous SFT/DPO catalog aliases in `training.model_defaults.TOKENIZER_MODELS`,
  generated from the full training renderer identity manifest, including dedicated
  models. Unknown or ambiguous aliases and other recipes require an explicit
  value. Explicit values always take precedence; this table is not an availability list.
- `log_path` — directory for `dataloader.json` and logs
- `trainer.training_shape_id` — selects a validated trainer profile. Trainer-only
  recipes can leave it unset for backend selection. For a new dedicated rollout,
  supply a profile with a linked deployment shape or set a compatible versioned
  `deployment.deployment_shape`. See [Training shapes](sdk-shapes.md).
- `trainer.use_reservation` — optional, default `True`. Tries reservation
  capacity first; set `False` to use shared trainer capacity. A
  full-parameter DPO reference trainer inherits the option and tries
  independently; an existing `trainer.job_id` is reused as-is.

SFT uses render workers and a bounded trainer submission pipeline controlled
by `pipeline_depth` (default four). Backward and optimizer requests are queued
together. On failure, use the last committed checkpoint. The client waits on
the remaining queue for up to one `step_timeout` during cleanup. It skips a
backward wait that was already interrupted and keeps waiting for that batch's
optimizer within the same budget. Submitted trainer requests can keep running
after the client stops waiting. DPO streams one policy optimizer batch at a time and scores each first-epoch batch on the frozen reference. A separate
reference trainer or serverless sampler scores at most one batch ahead. A
reference sharing the policy trainer scores the current batch only. Later
epochs stream the scored pairs from a local disk cache.

SFT and DPO report epoch, batch size, and mean and maximum text input length
for completed steps. Rendered rows left out of training are counted by reason.

DPO uses all valid preference pairs by default. Set `max_pairs` explicitly only
when intentionally limiting a run; the serverless demo uses `--max-pairs 32`.

The SAO/PPO recipe uses `actor_trainer` and `critic_trainer` instead of one
`trainer`; configure the two shapes and resume IDs independently.

RL-specific: use `async_rl_loop.py` for the primary rollout-function workflow,
`rl_loop.py` for a simpler synchronous loop, and
`recipes/experiment/ppo_value_head_loop.py` when the method needs a separately trained critic. Projection-head SAO is experimental and is not validated for every model.
See [`rl-async.md`](rl-async.md) for the async workflow.

Both GRPO loops train the trainer's built-in GRPO loss against the rollout
logprobs, with no reference model or KL. Their only objective fields are
`eps_clip` and `eps_clip_high`. Other objectives, reference KL, a recomputed
trainer anchor and sampling-support replay are forks of the train step; see
[`rl-custom-loss.md`](rl-custom-loss.md).
For optional KL, `training.utils.rl.reference` supplies a LoRA base-only
trainer adapter and a frozen inference-sampler adapter for full-parameter
tuning. Configure the reference outside either loop; the full-parameter path
does not require a reference training shape.

Forward/backward metrics retain Tinker's reducer suffixes after SDK request
chunking. Runtime input-sharding telemetry therefore appears as
`train/dp_sharded_counts:min`, `train/dp_sharded_counts:max`, and
`train/local_input_sequences:sum`. Consumers that need proof of the executed
path must require min and max to agree, then use the summed rank-local input
count. Do not change these to `:last`: Tinker does not support that reducer for
chunked forward/backward results and silently drops those metrics.

Distillation-specific: use `distillation_loop.py` for sampled-token OPD and the [external SDFT cookbook](https://github.com/fw-ai-external/tinker-cookbook) for top-K SDFT. Open [`sdk-distillation.md`](sdk-distillation.md) before changing its config, dataset format, or teacher scoring.

## Learning-rate schedule (SFT and DPO)

Set the recipe's `lr_scheduler` explicitly when the user requests cosine decay.
`learning_rate` is the peak rate; `warmup_steps` alone does not enable decay.
For an existing SFT or DPO `Config`, before calling the recipe:

```python
from fireworks.training.sdk.training_spec import CosineSchedule

cfg.learning_rate = 1e-4
cfg.lr_scheduler = CosineSchedule(warmup_steps=10, min_lr_ratio=0.1)
```

These numbers are illustrative; choose warmup relative to the run's total
optimizer steps. `warmup_ratio` is an alternative to `warmup_steps`; do not set
both. Set SFT's legacy top-level `warmup_steps` to zero when specifying warmup
inside `lr_scheduler`. The default schedule is constant. The recipe computes
the learning rate and passes it to each `optim_step`; no custom cosine loop
is needed.

The small serverless SFT/DPO example CLIs expose `--learning-rate` but not
`lr_scheduler`. Customize the Python recipe config instead of inventing a
`--lr-scheduler` flag. The legacy managed REST field `lrScheduler` is a
different input surface; use the recipe's snake-case fields on Training API.
See the [cookbook reference](https://docs.fireworks.ai/fine-tuning/training-api/cookbook/reference)
and [checkpoint selection](sdk-checkpoints.md#save-evaluate-and-promote-a-chosen-checkpoint).

## Logging and recovery

Recipes report progress through logs, W&B, and optional JSONL. The legacy managed `runner`
config, `RunnerIO`, and status/metadata/output-model file hooks are removed.
Use the recipe return value for final resource IDs. DCP checkpoints and
`dataloader.json` still own training recovery; serverless DPO also persists its
frozen reference in `reference_checkpoint.json` under `log_path` (override with
`reference_checkpoint_file`). Keep that file when resuming. Error types live in
`training.utils.errors`. Client phase tracing and the canonical JSONL
metrics ledger remain available.

## Resume

Keep DPO's dataset order, batch size, length grouping, render filters, and
valid-pair limit fixed so the saved row cursor resolves to the same pairs.

Auto-resume is scoped to one trainer. Pin both runs to the same trainer via `cfg.trainer.job_id` (all recipes; the reference trainer is SDK-managed, so there is no separate reference job id to pin), keep the same `log_path`, and rerun. `TrainingCheckpoints.resume()` lists the trainer's checkpoints on the control plane, picks the newest resumable row, and restores the rollout cursor from `dataloader.json`. See [`sdk-checkpoints.md`](sdk-checkpoints.md) for the full priority order and constraints.

## Initialize from another job

```python
config = Config(
    log_path="./new_run",
    init_from_checkpoint="i44pvd4syzg8hjfk:step-4",  # job_id:checkpoint_name
    ...
)
```

Loads DCP weights and optimizer state from the other job, then starts the new
recipe at step/cursor 0. For a full continuation, reattach to the same trainer,
keep the same `log_path`, and use auto-resume or
`"<current_job_id>:<checkpoint>"`. See
[`sdk-checkpoints.md`](sdk-checkpoints.md#cross-run-resume) for the serverless
cross-run reference format.

## Optional SFT generation comparison

For serverless SFT, set `generation_eval=True`. The recipe uses `evaluation_dataset`, or a seeded
20% holdout excluded from training, and samples up to `max_eval_seqs`
conversations, including image prompts. The last assistant turn selected by
`train_on_what` and the normalized per-message flags is the reference; earlier
turns are the prompt. After training, the base model and the final LoRA weights
answer each prompt with temperature 0 and at most 1024 generated tokens.
`log_path/generation_eval.json` stores
the prompts, references, answers and status. Its `checkpoints` are
`["Original", "Your model"]`; each `examples` entry has string `prompt` and
`reference` fields and two ordered `cells` with `output`, `tokens`, and
`stop_reason`. Prompts include all preceding turns with role labels; structured
message content is JSON-encoded. Cells without a generated answer have only
`output: ""`. There is no automatic scoring: `isCorrect` and `reason` are omitted,
so consumers must treat them as optional and hide correctness badges when absent.
Rows that cannot be sampled are logged without their message content and
skipped; they do not count toward `max_eval_seqs`. An empty 20% holdout skips
generation and still applies the loss-eval carveout when that is enabled. If
generation was requested and no row is usable, `generation_eval.json` is
rewritten with status `skipped` so a resumed run does not keep an older
comparison. After the final checkpoint, an inference failure
or a failure to write `generation_eval.json` is logged and does not fail the
training job. A requested cancellation still stops the job.

## RL specifics

RL details stay in this skill. Open only the relevant reference when working with the RL loops:

- [`rl-custom-loss.md`](rl-custom-loss.md) — what the loops train; swap the objective, add reference KL, recompute the anchor, replay sampling support
- [`rl-gradient-accumulation.md`](rl-gradient-accumulation.md) — `optim_step` normalization; the trap custom losses fall into
- [`rl-dynamic-filter.md`](rl-dynamic-filter.md) — `should_accept`, why zero-variance groups get dropped
- [`rl-hotload.md`](rl-hotload.md) — strict sync hotload, `weight_sync_timeout`, on-policy vs off-policy, base/delta chain
- [`rl-concurrency.md`](rl-concurrency.md) — sync batch concurrency vs async sample-level admission
- [`rl-sampling-timeouts.md`](rl-sampling-timeouts.md) — diagnose `DeploymentSamplerTimeoutError` from request shape and serving metrics
- [`rl-async.md`](rl-async.md) — `async_rl_loop.py` overlap recipe: sample-level cap, off-policy budget, complete-group submission
- [`client-phase-tracing.md`](client-phase-tracing.md) — export client-loop and custom harness spans to Perfetto, with an optional OpenTelemetry mirror

SFT / DPO / ORPO users do not need these.
