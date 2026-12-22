# Checkpoints — where state lives

The cookbook's checkpoint manager is `TrainingCheckpoints` in `training/utils/checkpoints.py`. The control plane is the source of truth for what checkpoints exist; the shared recipe’s cookbook-side state is `dataloader.json`, which records each saved checkpoint’s recipe step and `data_consumed` cursor.

## Two axes

`TrainingCheckpoints.save(name, *, resumable, promotable, data_consumed=None)` — pick capabilities independently:

- `resumable=True` → DCP write (weights + optimizer). Training can continue from this.
- `promotable=True` → sampler write (HF safetensors). Eligible for `promote_checkpoint`.
- Both → DCP + sampler in one call.

A resumable `save()` returns the exact DCP path from the SDK's `save_state()`
response; repeated saves of the same name in one manager return that same path.
Sampler-only saves return `None`.

`sft_loop.main()` returns `steps`, `job_id`, and `final_training_checkpoint`.
The checkpoint field is the final save's DCP path, usable with
`service.create_training_client_from_state(...)` in a later phase. It is `None`
when final saving is disabled or the invocation did not save a final DCP
(including a resume with no new optimizer steps). Keep the original run's
returned path when resuming such a completed run; do not derive it from the
step number or use the sampler export. For serverless runs, closing the SDK
client only closes its connections; leave `close_session_on_exit=False` while
later stages need session-scoped checkpoint listing or promotion.

Periodic dedicated recipe saves evaluate DCP and sampler cadences independently. When both are due on the same step, one call writes both checkpoint types. The final save is `resumable=True, promotable=True`. A `TrainingCheckpoints` instance writes each DCP name once: if a periodic save already wrote the final step's name, the final save skips the DCP write (serverless multi-session LoRA rejects same-name overwrites) and only refreshes `dataloader.json`. RL FILE weight sync saves sampler checkpoints with `save_weights_for_sampler_ext` and hotloads the returned snapshot identity; those sampler rows are separate from DCP resume saves. Negotiated RDMA weight sync publishes temporary GPU weights without creating sampler checkpoint rows. Explicit resumable/promotable saves remain necessary; see [transport negotiation](rl-hotload.md#transport-negotiation).

### Snapshot type is part of the contract

The path returned by `save_weights_for_sampler()` is an HF/PEFT sampler
snapshot, not a resumable training checkpoint. It may contain files such as
`adapter_config.json` and `adapter_model.safetensors`, but it has no DCP trainer
state or optimizer state. Do not pass that path to `load_state()` or
`create_training_client_from_state()`. The reverse fails too: a `save_state()`
DCP path is not a sampler snapshot, so `create_sampling_client(model_path=...)`
cannot load it. On serverless both look like `<account>/run-<id>/<name>`. The
`ref` of a `checkpoint_saved` progress event and a recipe's
`final_training_checkpoint` are DCP paths.

- Exact continuation: call `save_state()` after a successful `optim_step()` and
  resume from the returned DCP path. This restores weights and optimizer state.
- Weights-only LoRA initialization: use `load_adapter()` (or recipe
  `warm_start_from_adapter`) with the HF/PEFT adapter. The optimizer, schedule,
  recipe step, and data cursor start fresh.
- Sampling/hotload: use the identity returned by
  `save_weights_for_sampler()` with the sampler deployment.

When the SDK creates a sampling session from a checkpoint, its default HTTP
read timeout is 150 seconds so the server can wait for the checkpoint or
return a not-found error.

## Inflight sampling

Tinker-style [inflight sampling](https://tinker-docs.thinkingmachines.ai/tinker/howto/inflight_sampling/)
lets a training loop publish updated sampler weights and keep sampling without
blocking on every serving replica finishing its load. Call:

```python
sampling_client = training_client.save_weights_and_get_sampling_client(
    kind="inflight",
)
```

- `kind="snapshot"` (the default) preserves pinned snapshot behavior:
  `save_weights_for_sampler` followed by a sampling client pinned to that
  checkpoint. Use it for evaluation or promotion identities.
- `kind="inflight"` is serverless-only: it saves ephemeral sampler weights
  under an auto-generated name and publishes them non-blockingly through the
  session's `/api/v1/publish_inflight_weights` endpoint. Each call returns a
  `FiretitanSamplingClient` with the next monotonic `min_weight_version`, a fresh
  `cache_namespace`, and `inflight=True`. Every completion carries
  `Fireworks-Min-Weight-Version` and `Fireworks-Inflight-Sampling: 1` and
  composes `prompt_cache_isolation_key` from the namespace (or
  `<namespace>:<caller-key>`), so one client reuses KV across turns and weight
  updates while distinct inflight clients never share KV. Dedicated deployments
  reject `kind="inflight"`; use `kind="snapshot"` there.
- A request waits up to 90 seconds for its `min_weight_version` to load, then
  fails with HTTP 425. The SDK always uses that 90-second default; direct HTTP
  callers can shorten the wait with `Fireworks-Inflight-Wait-Timeout: <seconds>`
  (0 through 90). Values outside that range are rejected with HTTP 400.
- Ephemeral inflight checkpoints use random auto-generated names and are
  reclaimed by checkpoint retention/GC rather than deleted synchronously on
  publish; explicit `save_weights_for_sampler` calls are unaffected.
- `save_weights_and_get_sampling_client_async` and
  `save_weights_and_get_sampling_client_submit` provide async and future
  variants. Do not hard-code a region; let the service or deployment resolve
  placement.

The trainer API rejects an existing non-DCP directory before distributed
checkpoint loading, so a sampler/DCP type mismatch is returned as a
request-level user error rather than a trainer-wide failure.

## Before planning LoRA continuation

Record the source base model, adapter rank, and checkpoint type before presenting
a continuation plan. Use the source run config and available adapter metadata;
if the source rank is unknown, resolve it before launching. Distinguish DCP
resume (`init_from_checkpoint`, weights and optimizer) from weights-only adapter
initialization (`warm_start_from_adapter`, fresh optimizer/schedule/cursor).

Keep the source's effective LoRA rank for continuation. A rank-16 adapter does
not become a trainable rank-32 adapter by requesting a larger slot: supported
padding into a larger slot preserves the adapter's effective rank. Pool
`max_lora_rank` is capacity, not a rank-conversion operation. If the experiment
requires rank 32, plan a fresh rank-32 run from the base model. Verify base-model
and adapter-module compatibility too; do not promise cross-rank conversion or
assume a configuration accepted at planning time proves restore compatibility.

## Save, evaluate, and promote a chosen checkpoint

Decide the evaluation metric and save cadence before training. Saving a DCP
for recovery, exporting sampler weights, and promoting an export to a model
are separate operations. `output_model_id` requests promotion of the newest
promotable checkpoint (normally the final save); it does not select the best
checkpoint by an evaluation metric. Omit it when selecting checkpoints yourself.

For SFT/DPO, configure intermediate exports on the Python recipe `Config`:

| Plan | Configuration | Intermediate checkpoint capabilities |
|---|---|---|
| LoRA epoch ends and timed saves | Leave `dcp_save_interval` and `checkpoint_interval_minutes` unset | Resumable and promotable; default 30-minute schedule plus epoch ends |
| Explicit step cadence | `dcp_save_interval=N`, `sampler_save_interval=N`, `checkpoint_interval_minutes=0` | Both at every N optimizer steps |
| Recovery saves only | `dcp_save_interval=N`, `sampler_save_interval=0`, `checkpoint_interval_minutes=0` | Resumable only; cannot promote these DCP saves |

The serverless SFT/DPO CLIs inherit this LoRA default. Use
`--dcp-save-interval`, `--sampler-save-interval`, and
`--checkpoint-interval-minutes` to override it. A short one-epoch run may have
only its final checkpoint; request a step cadence when intermediate evaluation
is needed. With `save_final_checkpoint=True` (the default), the final save is
resumable and promotable even without `output_model_id`. Logs describe the
resolved LR schedule, checkpoint capabilities, and promotion destination;
recovery-only intermediate saves produce a warning.

To compare intermediate checkpoints:

1. Save sampler exports at the intended evaluation points. List the actual
   checkpoint rows and keep only `promotable=True` candidates from the intended
   run. A DCP-only row cannot be made promotable merely by calling promotion.
2. Promote each candidate needed for inference evaluation to a distinct model
   ID, then evaluate with the same held-out dataset and serving setup. Promotion
   itself does not launch training; serving/evaluation is separate and billable.
3. Choose by the user's acceptance metric. For tool-use tasks, enforce forbidden
   tool-call, task-success, and latency criteria; loss is a diagnostic and must
   not override those gates. Record the checkpoint name, model ID, and scores.

For **serverless sessions**, retain the owning session name from the run logs
and keep `close_session_on_exit=False` until listing/promotion is complete.
Use the session endpoints, not an underlying shared trainer's job ID:

```python
# fw is a configured FireworksClient.
rows = fw.list_training_session_checkpoints(
    "accounts/<account>/trainingSessions/<session>"
)
candidates = [row for row in rows if row.get("promotable")]
# After selecting a candidate from the intended run, pass its full name unchanged:
model = fw.promote_session_checkpoint(
    name=selected_checkpoint_name,
    output_model_id="candidate-step-20",
    base_model=base_model,
)
```

For **dedicated trainer jobs**, use
`training/examples/tools/list_checkpoints.py --job-id <job> --promotable-only`,
then `promote_checkpoint.py --job-id <job> --checkpoint-name <listed-name>
--base-model <base-model> --output-model-id <unique-model-id>`.
Those tools take RLOR job IDs, not serverless session IDs. See the
[serverless promotion guide](https://docs.fireworks.ai/fine-tuning/training-api/serverless#promote-a-sampler-checkpoint-to-a-model).

## `dataloader.json`

Each successful resumable save binds a trainer reference to the recipe step and dataset cursor in `{log_path}/dataloader.json`. Use a separate log directory for each independent training run and retain it with the checkpoint.

```json
{"schema_version":3,"checkpoints":{"trainer-id:step-10":{"step":10,"cursor_state":{"data_consumed":40,"resolved_ranges":[],"source_signature":null}}}}
```

Dedicated entries use `<trainer_job_id>:<saved name>`. Serverless entries use `<account>/<run>/<saved name>`. The trainer's save response supplies the checkpoint name. Resume reads the matching entry before loading weights and optimizer state. Missing or malformed current state stops an exact resume. A saved row cursor of zero resumes at row zero.

Both async RL recipes also save any committed ranges beyond the contiguous prefix and the dataset signature. They skip those ranges on restart and reissue unfinished rows. Keep the original dataset order, shuffle settings and seed. Appending rows is supported for a single unshuffled epoch when the original prefix matches. Other recipes store an empty range list for contiguous progress.

Dedicated trainers can overwrite a physical step directory. Before a save, the Cookbook fences entries the write could replace, then restores unaffected entries when the trainer acknowledges its exact path. In SFT, DPO, and both RL loops, an acknowledged optimizer update protects the last saved physical step from the next write. Without that acknowledgement the last step can be overwritten, so an interrupted save leaves only provably unaffected entries eligible for recovery. The optimizer result never determines the dataset cursor. If persisting the cursor fails after acknowledgement, retry the same save in the same process to commit the original cursor and checkpoint. Auto-resume selects the newest committed pair present on the trainer. The manifest retains up to 20 entries.

**Deprecated formats.** The compatibility reader accepts unversioned local JSON, v1 scalar or prefix records, and v2 prefix or sparse records. A historical point restored before migration keeps its verified owner. Remaining unscoped entries are archived and cannot match a new run by basename. An old zero with unknown provenance retains its historical behavior. A historical prefix alone cannot identify rows that trained out of order. To initialize new training without a cursor, use the documented weights-only initialization.

## Caller-owned serverless SFT

An orchestrator can call `sft_loop.main(config, runtime=runtime)` with the
`SFTRuntime` protocol from `training.utils.sft_runtime`. The runtime supplies
`service`, `checkpoint_client`, `check_active()`, and
`checkpoint_saved(reference, cursor_path)`. Both clients must authenticate to
the same account. The recipe creates a training client on the supplied service
and leaves both clients open for later stages. The caller retains ownership of
session cleanup. The default invocation without a runtime is unchanged.

This path requires `serverless=True`, `close_session_on_exit=False`, a local
`log_path`, and `generation_eval=False`. `check_active()` may raise to stop new
training submissions, checkpoint saves/loads, or evaluation; operations already
submitted can finish. Runtime failures propagate, including during evaluation.
The orchestrator must retain its exclusive execution lease and handle cleanup.

`TrainingCheckpoints(on_checkpoint_saved=...)` invokes the callback after the
DCP and its `dataloader.json` entry commit, before any sampler export. The
callback receives the exact DCP save response and local manifest path, including
when a repeated save reuses that DCP. Durably publish them together before
returning. A callback failure aborts training without attempting sampler export;
retrying the same save retries publication. Weights without the matching cursor
are not a complete recovery point.

For recovery, start a new session and restore the selected checkpoint and its
matching data cursor. Session lifetime is separate from checkpoint retention: verify the exact saved DCP or
sampler checkpoint and its source metadata before recovery, and create a new
session rather than trying to revive an expired one. Checkpoint bytes remain
subject to the [serverless retention policy](https://docs.fireworks.ai/fine-tuning/training-api/serverless);
the local ledger cannot extend that policy.

## When each axis is used

- `cfg.dcp_save_interval` > 0 → recipe writes resumable DCP checkpoints every N steps.
- `cfg.sampler_save_interval` > 0 → recipe writes promotable sampler checkpoints every N steps.
- `cfg.checkpoint_interval_minutes` > 0 (SFT and DPO recipes) → recipe writes a resumable + promotable checkpoint at every epoch end and every `max(N minutes, estimated run time / 20)` within an epoch. The last epoch end is covered by the final checkpoint, or saved by the schedule when `save_final_checkpoint=False`. This replaces `dcp_save_interval`; setting both logs a warning.
  - A set `sampler_save_interval` replaces the timed interval, so those saves are full save points too.
  - With a held-out set (`evaluation_dataset`, or `eval_auto_carveout`), every save point, including the final checkpoint, logs `checkpoint_eval/*` at its step, always on the same first 128 held-out examples (the whole set when it has 128 or fewer). Epoch ends also log the full-set `eval/*`. Without a held-out set, save points are unscored.
  - SFT: when held-out loss is the selection metric, rank checkpoints by `checkpoint_eval/loss` (lower is better), the token-weighted cross-entropy; `/ppl` is logged alongside.
  - DPO: when held-out loss is the selection metric, rank checkpoints by `checkpoint_eval/loss`, the held-out DPO loss (lower is better), as SFT does. Task-specific acceptance gates take precedence over loss ranking. `/accuracy` (preference accuracy), `/margin` (log-ratio margin, as `train/margin`), `/chosen_logprob`, `/rejected_logprob`, and `/chosen_logprob_delta` (chosen logprob minus the reference's; negative means likelihood displacement) are logged for monitoring. The reference is the same frozen reference DPO training uses, and its held-out logprobs are computed once before training. An explicit DPO eval set uses its first 1,000 valid pairs. DPO logs `checkpoint_eval/*` only at steps that get a checkpoint, including the final checkpoint without the schedule. ORPO has no held-out eval.
- Managed LoRA SFT/DPO set `checkpoint_interval_minutes` to 30. Managed ORPO and full-parameter SFT/DPO keep `dcp_save_interval` at 20. All managed SFT/DPO/ORPO set `sampler_save_interval` only when `sampler_checkpoint_save_interval_steps` is positive.
- End of training → recipe calls `ckpt.save(resumable=True, promotable=True, ...)`.
- `cfg.output_model_id` set → recipe also calls `ckpt.promote_latest(output_model_id, base_model)`.
  It promotes the newest promotable row of the current run. The row confirmed by
  the most recent promotable `save()` in the same process stays eligible even if
  the promote-time list omits it, including a save skipped because the row
  already existed. If that save timed out waiting for its row, there is no such
  fallback. An empty or failed list is retried twice before it raises.

The SFT, DPO and ORPO recipes save periodic checkpoints by default. A LoRA SFT/DPO run that sets neither `dcp_save_interval` nor `checkpoint_interval_minutes` uses the 30-minute schedule, as managed LoRA jobs do. Full-parameter SFT/DPO, ORPO and the decision recipe save a resumable checkpoint every 50 steps. Managed ORPO and full-parameter jobs save every 20 steps, but a full-parameter save writes the whole model and its optimizer state, so the recipes space them further apart. An explicit value wins: a `dcp_save_interval` alone keeps a LoRA run on the step cadence. Set both to `0` to turn periodic saves off. `sampler_save_interval` defaults to `0`, and the RL recipes keep `dcp_save_interval=0`.

Managed job checkpoints are listed through the control-plane parent job APIs:

- `FireworksClient.list_training_job_checkpoints(parent)`
- `FireworksClient.promote_training_job_checkpoint(name=..., output_model_id=..., base_model=...)`

Both use the common `TrainingJobCheckpoint` API. Set `parent` to
`accounts/<account>/supervisedFineTuningJobs/<job>` for SFT or
`accounts/<account>/dpoJobs/<job>` for DPO/ORPO. Pass the returned checkpoint
`name` unchanged when promoting. Existing RLOR and training-session APIs
retain their own messages and methods.

Filter on `promotable` before promoting, as with `list_checkpoints(job_id)`.

## Delta chain (sampler `checkpoint_type`)

This is an SDK-level detail, surfaced when you call `save_weights_for_sampler_ext` directly. For full-parameter training, only `base` sampler saves are promotable; `delta` saves are not. LoRA always saves the full adapter, so every LoRA sampler checkpoint is promotable. The SDK-managed sampler backend records the base-then-delta chain for recipe hotload; recipe-level `ckpt.save(promotable=True)` always saves `base`. Full-parameter recipe saves keep the resumable name `step-N` and export the promotable sampler as `step-N-base`, preserving any live hotload delta named `step-N`. Promotion by the original logical name, including `step-N-cal`, also accepts its full-parameter `-base` export in the current run. Initial FILE publication after full-parameter resume also uses `step-N-base`, so it preserves the previously published `step-N` delta. LoRA and RDMA publication are unchanged.

Serverless training does not support `checkpoint_type="merged_base"`. Omit `checkpoint_type` to save the LoRA adapter. To export a full model with the adapter merged, use a dedicated trainer.

On a dedicated LoRA trainer, set `checkpoint_type="merged_base"` for a full export. Instead of saving the standalone adapter, the trainer folds the active adapter into the base weights (`W <- W + scaling*(B@A)`), strips the adapter metadata, and exports a full base checkpoint that promotes as `INFERENCE_BASE` / `HF_BASE_MODEL`. The session must have a non-trivial adapter — either trained in this run, or loaded via `load_adapter` / the recipe `warm_start_from_adapter`; a fresh LoRA session has zero-delta weights, so the save fails with a user error instead of producing a checkpoint. A successful merged-base save is a full standalone checkpoint, so — like `base` — it never participates in the delta chain. Note this client-side adapter load is the supported path; control-plane `warmStartFrom` of a LoRA addon is **not** effective and is rejected for service-mode RLOR jobs.

For a merged-base save, optional `export_precision` selects the final checkpoint encoding: `source`, `bf16`, `nvfp4`, `mxfp8`, or `fp8_block128`. It defaults to `source`; callers do not provide the input precision. The trainer resolves the target from source metadata or the explicit override, then uses the same projection pipeline for both: dequantize, merge in BF16/FP32, encode the target, and stage it immediately. Dense models quantize MLP projections; MoE models quantize routed-expert projections. Packed source INT4 is regenerated with its original pack metadata. Promotion copies the resulting artifact without another precision conversion.

Prefer the `source` default whenever possible. Explicit conversion is an advanced, use-at-your-own-risk override: its generated tensor layout or quantization config may not match the model architecture or downstream serving precision. Before promotion, verify that serving loads the exported checkpoint and run an inference smoke test. If source metadata describes an unsupported format, the export fails instead of silently guessing; choose an explicit target only after confirming that target is supported for the model and serving path.

Two ways to use it:

- **During a LoRA training run** — to emit a full `HF_BASE_MODEL` instead of a `HF_PEFT_ADDON`, save the final promotable checkpoint directly with `client.save_weights_for_sampler("final-merged", checkpoint_type="merged_base")`. Source-format export is the default; pass `export_precision` only to request an output override. Do not rely on `TrainingCheckpoints.save(promotable=True)` (which always saves `base`). The adapter is already loaded in-session, so no separate merge step is needed.
- **Merge an existing adapter** (no further training) — the standalone `training/examples/tools/merge_lora_and_promote.py` script drives it end to end (provision → `load_adapter` → `merged_base` save → promote). Pass `--adapter-model` as the Fireworks PEFT model resource.

---

## Warm-start from a promoted adapter (LoRA only)

On a Dedicated Training recipe that supports adapter warm starts, set
`warm_start_from_adapter` to the promoted PEFT Model resource name
(`accounts/<account>/models/<name>`).

```python
cfg = Config(
    base_model="accounts/fireworks/models/qwen3-8b",
    lora_rank=16,
    warm_start_from_adapter="accounts/<acct>/models/my-lora",
    init_from_checkpoint=None,
    ...
)
```

Semantics: weights-only load — LoRA A/B matrices initialize from the adapter; optimizer, LR schedule, and data cursor start fresh. The adapter must be a promoted PEFT Model resource name (`accounts/<account>/models/<name>`). Pass the promoted model's resource name.

Use the adapter's base model and LoRA rank. To continue from an existing promoted
adapter when its DCP checkpoint is unavailable, pass that adapter's Model resource
name directly as above. Start a fresh trainer run so an existing resumable
checkpoint does not take priority. The recipe starts at step and data cursor 0;
configure the dataset and training duration for the additional training you want.

Priority inside `TrainingCheckpoints.resume` (highest first):

1. `init_from_checkpoint` — explicit DCP load. A dedicated
   `<current_job_id>:<checkpoint>` or serverless current-run bare reference
   restores weights, optimizer, recipe step, and the local dataset cursor.
   Dedicated bare/cross-job references restore weights and optimizer but
   start at recipe step/cursor 0. Serverless cross-run references restore the
   recipe cursor from the matching entry at the same `log_path`. A missing
   entry stops continuation before trainer state is loaded.
2. Newest resumable row on the control plane for the current trainer — auto-resume.
3. `warm_start_from_adapter` — fresh start with adapter weights.
4. None — fresh start from `base_model`.

Auto-resume propagates checkpoint-listing failures; retry after the API recovers.
A current committed cursor with no matching resumable checkpoint raises an error. An explicit v3 reference selects its own cursor even when another run used the same checkpoint name. An orchestrator may explicitly set `prefer_current_run_checkpoint=True` to continue its current run from its latest committed pair. The previous `strict_resume=False` behavior applies only to deprecated, unscoped recovery records.

**Constraints (enforced by `validate_warm_start_config`):**

- `warm_start_from_adapter` and `init_from_checkpoint` are mutually exclusive.
- Requires `lora_rank > 0`. Full-parameter continue-training uses `base_model` instead.

Exposed by `sft_loop`, `dpo_loop`, `orpo_loop`, `rl_loop` and `async_rl_loop`.

## Cross-run resume

Auto-resume (priority 2) is **scoped to one trainer job**. If you re-run with the
same `log_path` but provision a fresh trainer, the Cookbook stops when the
directory contains committed v3 progress and the trainer has no matching
checkpoint. Reattach the original trainer for full continuation, or use a new
log directory for a fresh run.

For a full continuation, pin both invocations to the same trainer via
`cfg.trainer.job_id`, keep the same `log_path`, and use auto-resume. An explicit
dedicated full resume uses `"<current_job_id>:<checkpoint>"`; an explicit
serverless current-run full resume uses a bare checkpoint name. The local
`dataloader.json` is cookbook-owned; it must still be present to recover the
dataset cursor.

A dedicated SFT, DPO or ORPO run keeps the trainer it created when it stops on
an exception, interrupt or signal after the trainer is ready, and logs the
`trainer.job_id` to resume with. Rerun with that `trainer.job_id` and the same
`log_path`: auto-resume loads the newest checkpoint committed to that
`log_path`, which restores the weights, optimizer and step, and for SFT and DPO
the dataset cursor. If the run saved no checkpoint, there is nothing to resume.
A LoRA rerun on the kept trainer then starts at step 0 with a fresh adapter. A
full-parameter trainer that is still running holds the weights the failed run
trained, so delete it and start a new run without `trainer.job_id`.

A run that finishes deletes the trainer it created. A run that keeps its trainer
records it in `kept_trainer.json` under `log_path`, so the rerun with the same
`log_path` and that `trainer.job_id` deletes the trainer when it finishes, and
keeps it again if it stops early. A run that reattaches to any other trainer
never deletes it. A kept trainer bills per GPU-hour until its inactivity timeout
stops it (60 minutes by default), and a run that reattaches restarts it. To give
up on a kept trainer, delete it with `TrainerJobManager.delete(<job_id>)`, or
have the user run `firectl rlor-trainer-job delete <job_id>`.

To initialize a new recipe run from another DCP checkpoint:

- Dedicated: use `init_from_checkpoint=f"{prior_job_id}:step-N"` for a
  cross-job checkpoint, or a bare checkpoint name for a phase handoff on the
  current trainer. A bare dedicated name starts the recipe at step 0 for
  phase handoffs.
- Serverless: use the fully-qualified
  `"<account>/run-<32 lowercase hex>/<checkpoint>"` logical name. Bare names
  refer to the current run. Use the full logical name to select a checkpoint
  from another run.

These fields accept logical checkpoint names. Raw storage URIs and filesystem
paths are rejected.

### Serverless: every resume starts a new run

Each serverless training client gets a new `run-<32 lowercase hex>` ID,
including the one a resume creates. Checkpoints saved after a resume live under
that new run, even when their names continue the old step count:

```text
<account>/run-aaaa…/step-6    # saved by the first run
<account>/run-bbbb…/step-66   # saved after resuming from run-aaaa…/step-6
<account>/run-aaaa…/step-66   # never existed
```

- Persist the exact path that `save_state()` returns, together with its
  `dataloader.json` cursor, and resume from that path. Never build a reference
  from a remembered run ID and a step number: after the first resume, the
  remembered run ID is stale.
- For a full continuation, load it with `load_state_with_optimizer(path)` or
  `create_training_client_from_state_with_optimizer(path)`. The plain
  `load_state` and `create_training_client_from_state` restore weights only.
- If the path was lost, list the checkpoints of the session that saved it with
  `FireworksClient.list_training_session_checkpoints(...)` to find the newest
  DCP save. Do not guess the run ID; if the saving run is still unclear, ask
  support with the session IDs instead of retrying.
- "Checkpoint does not exist" for a `<account>/run-…/<name>` reference usually
  means the name was saved under a later run. Retrying the same reference
  cannot succeed; fix the reference.

Cross-job DCP initialization restores weights and optimizer state but resets
the recipe step and cursor. Serverless cross-run continuation also restores
matching committed client state from the same `log_path`. A versioned manifest
with no entry for the selected checkpoint is an incomplete recovery point and
is rejected; it never silently replays the dataset with an advanced optimizer.

Explicit references retain priority over current-run checkpoints by default.
SFT/DPO's `prefer_current_run_checkpoint=True` opts continuation into preferring
newer complete checkpoints saved by the replacement run; managed serverless
resume sets this automatically. If the replacement has no complete save, it
continues from the previous-attempt reference instead. Failed relaunches reuse
an already prepared session, and attempts that fail before their first save
retain the prior recovery reference.

Managed parent checkpoint APIs retain prior attempts' original session and storage
bindings. Historical checkpoints remain listable and independently promotable
while a replacement run has not yet bound, and after it moves to another trainer.
Resume also recreates a missing owned output-model placeholder before dispatch;
it does not overwrite unrelated models that reuse the name.

An SFT resume can restore the final training step with no batches left to train.
With `save_final_checkpoint=True` and `output_model_id` set, it still exports a
promotable sampler checkpoint from the loaded weights and retries promotion
before reporting completion. It does not rewrite the resumable DCP checkpoint
when no optimizer steps ran. Export or promotion errors fail the attempt.
Final SFT promotion selects the final step's sampler checkpoint in both dedicated
and serverless runs. Resuming an older completed checkpoint does not promote a
newer export retained on the same trainer.

Serverless DPO stores its fixed reference at a stable job-level
`reference_checkpoint_file` (default: `reference_checkpoint.json` under `log_path`).
A resumed DPO run with no recoverable reference is rejected rather than
snapshotting a different policy. DPO replays deterministic rendering/reference
cache order while skipping optimizer updates for already consumed batches, both
in epoch zero and in later cached epochs. Final export is retried even when the
restored cursor has no remaining batches.

`TrainingCheckpoints.resume(..., restore_optimizer=False)` always honors the
explicit checkpoint as a weights-only initialization and resets recipe step
and cursor, even when current-run preference is enabled. For HF/PEFT adapter
weights with a fresh optimizer, use `warm_start_from_adapter` on supported
(non-serverless) recipes.

The Muse Glimmer starter (`training/examples/sft/muse_glimmer_starter.py`) runs
a serverless LoRA loop with `launch --surface serverless`. It saves a
resumable checkpoint every 20 optimizer steps (`--dcp-save-interval`; `0` turns
saving off) and prints each `<account>/run-<id>/starter-step-<N>` reference.
Those are DCP references: use them with `--init-from-checkpoint` or
`load_state*`, never with `create_sampling_client`. To sample the adapters,
also after the run ends, use the `starter-base` and `starter-tuned` sampler
checkpoints: the final summary prints the tuned path, and `summary.json` lists
both under `sampler_checkpoints`. A run that fails or is interrupted prints the
`launch` command that continues it: the run's flags plus
`--init-from-checkpoint <reference>`. After any other
stop, build that command from the newest printed reference. The resumed run
restores the adapter and optimizer state, saves it again in its own session,
and skips the steps already done. A session can expire while its saved DCP
remains available under the serverless retention policy. Verify the exact
checkpoint and matching cursor before resuming into a new session. Obtain the
normal launch approval when the resumed work is not already authorized.

---

## `output_model_id` validation

**Cap: 63 chars, charset `[a-z0-9-]`.** A longer or otherwise-invalid ID is rejected server-side with HTTP 400. Once rejected, that same `checkpoint_id` can later return "not found in GCS" (the staged blob is no longer usable).

**Validate client-side before every promote:**

```python
from fireworks.training.sdk import validate_output_model_id

errors = validate_output_model_id(output_model_id)
if errors:
    raise ValueError("\n".join(errors))
```

When deriving `output_model_id` from a long policy / run name, trim the prefix before the step suffix:

```python
# Bad:  "<long-workflow>-<long-policy>-<long-base-model>-step-14"  # 70+ chars → HTTP 400
# Good: "my-policy-step-14"
output_model_id = f"{short_policy}-step-{step}"[:63].rstrip("-")
```

---

## When promote fails

If `promote_checkpoint` returns `checkpoint "<name>" not found in GCS`:

1. Call `FireworksClient.list_checkpoints(job_id)` (or run the `list_checkpoints.py` CLI wrapper) to see which rows the server will actually accept. See [`sdk-tools.md`](sdk-tools.md#listing-checkpoints-fireworksclientlist_checkpoints).
2. Make sure your `output_model_id` passes `validate_output_model_id` and retry `promote_checkpoint.py` against one of those rows.
3. If every promotable row still fails, **reach out to Fireworks support** to check whether the sampler can be recovered from the saved training state.

Use the row's full `name=` from `list_checkpoints` for promotion.

## Case-study curriculum state

The Open Weight Room lipogram loop also maintains a Python-side reward phase. Its DCP weights/optimizer do not contain that state. Auto-mode resume requires `--resume-reward-state` with the checkpoint-bound `<checkpoint>.reward-state.json` written by the loop. Keep it with the run artifacts; a missing or mismatched sidecar is an error before trainer creation. A fixed `--reward-phase ramp` or `strict` deliberately overrides the curriculum. This does not alter the SDK checkpoint format.
