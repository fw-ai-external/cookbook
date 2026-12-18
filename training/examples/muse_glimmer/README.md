# Muse Glimmer mini cookbook

Fine-tune Muse Glimmer 30B on a public Hugging Face example or your own data.
The free Muse Glimmer 30B LoRA SFT promotion covers runs started before
`2026-12-08T00:00:00-08:00`. After that, training is billed at the live rates on
<https://fireworks.ai/pricing>, so `launch` needs `--allow-paid` to confirm a paid
run. For a free first run, train GLM 5.3 Flash or Inkling 2 Small on the
[free Serverless Training tier](https://docs.fireworks.ai/fine-tuning/training-api/free-training).
Muse Glimmer is not on the free tier. If you configured `FIREWORKS_TRAINING_TIER=free`
for other runs (in your shell or `.env`), prefix the approved Muse launch with
`FIREWORKS_TRAINING_TIER=paid`.

| | |
|---|---|
| Base model | `accounts/fireworks/models/muse-glimmer-30b` |
| Tokenizer | `meta-models/Muse-Glimmer-30B` |
| Renderer | `muse_glimmer` |
| Public examples | [Prompt routing](https://huggingface.co/datasets/SupraLabs/Prompt-Routing-Dataset) and [receipt extraction](https://huggingface.co/datasets/naver-clova-ix/cord-v2) |

## Setup

```bash
git clone --depth 1 https://github.com/fw-ai-external/cookbook && cd cookbook/training
python3 -m venv .venv && source .venv/bin/activate && pip install -e .  # Python 3.11+
read -s FIREWORKS_API_KEY && export FIREWORKS_API_KEY  # never paste it into chat
```

Create the key at <https://app.fireworks.ai/settings/users/api-keys>, or put
`FIREWORKS_API_KEY=...` in a gitignored `training/.env`.

## Download a public example at runtime

The helper downloads a public Hugging Face dataset, converts it to chat JSONL,
and caches it locally. It does not read or create a Fireworks account dataset.
Choose `prompt-router` for classification or `cord-receipts` for vision:

```bash
python -m examples.sft.example_datasets --example prompt-router
python -m examples.sft.example_datasets --example cord-receipts
```

The 600-row prompt-routing subset, the 300-row receipt subset, and the conversion
logic match the existing prompt-router and CORD-v2 case-study notebooks. Receipt
conversion resizes and embeds images as JPEG data URIs. An existing output file
is reused; replace it explicitly to fetch a fresh copy.

## SFT with a base-versus-tuned evaluation

The starter runs on Serverless Training and compares base and tuned adapters on
held-out rows. `plan` is read-only. `prepare` is local and free: it validates
the input without rewriting it, holds out 40 rows, writes the train and holdout
splits, and renders one example for inspection.

```bash
RUN=tickets-$(date +%Y%m%d-%H%M%S)  # use a fresh ID for every run
python -m examples.sft.example_datasets --example prompt-router
python -m examples.sft.muse_glimmer_starter prepare --file prompt-router.jsonl --run-id $RUN
python -m examples.sft.muse_glimmer_starter plan --surface serverless --file prompt-router.jsonl
python -m examples.sft.muse_glimmer_starter launch --surface serverless --file prompt-router.jsonl --run-id $RUN --allow-paid
```

The starter uses the Serverless Training API. Follow the
[Managed Training migration guide](https://docs.fireworks.ai/fine-tuning/migrate-from-managed-training)
for an existing Managed job.

Inspect the rendered example before launching. The script rejects rows longer
than `--max-seq-len` (2,048) and runs one epoch of cross-entropy training. It
writes metrics, base and tuned predictions, and a comparison summary to
`muse_starter_logs/$RUN/`. Per-key JSON accuracy and exact match are included.

While it runs, the terminal shows when the script connects, each step's loss,
each checkpoint, and both evaluations, and says before it promotes the model.
If the training pool is full, it prints how long it has been waiting every 30
seconds. The same events go to `progress.jsonl` in the run directory as they
happen, and `run.html` there is a page with a loss chart that updates itself
until the run ends. While it runs, the script serves both on a local address
and prints the links, such as `http://127.0.0.1:52345/<random>/run.html`.
Cmd-click one (Cmd-double-click in macOS Terminal) to open it in your browser.
Agents give you the same links. When the script exits, the summary points to the saved
copy of the page. To see this output and page without an account or cost, run
`python -m training.examples.tools.progress_demo` from `training/`.

In-session sampling does not require a deployment but is billed per token
separately from training. The run reports its sampled token counts. The
tuned checkpoint is promoted to
`accounts/<account>/models/muse-starter-sl-$RUN`; pass `--no-promote` to skip.

The run also saves the base and tuned adapters as sampler checkpoints. The
final summary prints the tuned one's path, and `summary.json` lists both under
`sampler_checkpoints`. They can be sampled after the run ends, for about 30
days, from a new serverless client:

```python
import os
from fireworks.training.sdk import FiretitanServiceClient
from training.renderer.tokenizer import get_tokenizer

service = FiretitanServiceClient(api_key=os.environ["FIREWORKS_API_KEY"],
                                 base_url="https://api.fireworks.ai/training/v1/serverless")
sampler = service.create_sampling_client(model_path="<sampler_checkpoints.tuned from summary.json>",
                                         tokenizer=get_tokenizer("meta-models/Muse-Glimmer-30B"))
# sampler.sample(...) as in the starter's evaluate(); call service.close() when done.
```

Every 20 optimizer steps the run saves a resumable checkpoint, the LoRA weights
and optimizer state, and prints its `<account>/run-<id>/starter-step-<N>`
reference. These checkpoints only resume training, through
`--init-from-checkpoint` or `load_state`; `create_sampling_client` cannot load
them. `--dcp-save-interval N` changes the interval, and `0` turns saving off.
If the run fails or you stop it with Ctrl-C, it prints a `launch` command that
continues from the newest checkpoint with `--init-from-checkpoint <reference>`;
after any other stop, rerun the same `launch` with that flag and the newest
printed reference. The resumed run restores the weights and optimizer state,
skips the steps already done, and evaluates the base model again for the
comparison. Keep the checkpoint reference and verify the checkpoint is still
available before resuming into a new session.

## Your chat data

Supply a local JSONL file in this format instead of the public example:

```json
{"messages": [{"role": "system", "content": "Classify this request."}, {"role": "user", "content": "My invoice is wrong."}, {"role": "assistant", "content": "{\"category\":\"billing\"}"}]}
```

Do not silently drop or rewrite malformed rows. If corrections are needed, make
a separate copy with the data owner's approval. A few hundred clean rows are
enough for a first signal.

## RL on DeepMath (paid)

Price a run before launching it, and keep its first run small:

```bash
python -m examples.rl.deepmath.train_deepmath_serverless \
  --base-model accounts/fireworks/models/muse-glimmer-30b \
  --tokenizer-model meta-models/Muse-Glimmer-30B --renderer-name muse_glimmer \
  --max-rows 32 --prompt-groups-per-step 8 --completions-per-prompt 4 \
  --max-completion-tokens 4096 --max-seq-len 8192 --lora-rank 8
```

Watch verifier reward, evaluation score, and gradient norms. RL mutations need
the same plan review and approval as any other paid training run.

## Cleanup

```bash
python -m examples.sft.muse_glimmer_starter cleanup --run-id $RUN
```

This deletes the saved serverless model if it exists. The starter releases the
training slot on exit after a successful promotion, Ctrl-C or an error, so a
resume can start right away. Otherwise the session expires when idle.
Checkpoint retention is separate from session expiry.
Deployments are billed per GPU-hour.

## With a coding agent

Install the cookbook skills ([Getting started](../../../skills/GETTING-STARTED.md))
and ask for the prompt-router or receipt-extraction example. The agent downloads
the chosen data locally with the helper above, shows the training plan and cost,
waits for your approval, then runs and reports the job.
