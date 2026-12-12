# Starter jobs

Offer these when the user is greenfield, asks what they can try, or wants a
first successful training run. Prefer a starter over a long interview when the
user has not named their own dataset.

Selecting a starter sets `completion_gate_bypassed: true` and goes straight to
Configure's fast path: read-only preflight plus the complete final plan in the
same turn. Do not add a separate readiness-package or handoff question; the
user's next approval launches the job.

## Free tier

Source: <https://docs.fireworks.ai/fine-tuning/training-api/free-training>. A
Serverless Training run with `training_tier="free"` (`--training-tier free`)
on `accounts/fireworks/models/glm-5p3-flash` (GLM 5.3 Flash) or
`accounts/fireworks/models/inkling-2-small` (Inkling 2 Small) costs `$0` for
trainer tokens and in-session checkpoint sampling. Each account gets 1 active
free run per model, and free runs use spare capacity and can wait behind paid
work, so they can be slower. Deployments are priced separately. The SDK default is
`paid`, and the account still needs a payment method on file. Say this in one
or two lines; do not list every limit unless the user asks.

The cookbook has no tokenizer default for Inkling 2 Small yet, so every
cookbook run on `accounts/fireworks/models/inkling-2-small` needs
`--tokenizer-model thinkingmachines/Inkling-2-Small`. Without it the SFT and
DPO scripts stop before creating a session, and the DeepMath RL script falls
back to its Kimi K3 tokenizer.

Before calling a starter free:

1. Confirm the plan's model is one of the two above and the plan sets
   `training_tier: free`.
2. Keep paid work (deployment, inference evaluation) out of the plan or show it
   as a separate line that needs its own approval. Say `separately priced`
   unless its live rate was fetched in this transcript.
3. If the free run for that model is already taken
   (`FREE_TIER_CONCURRENCY_LIMIT`), say so. The user can wait for it to finish,
   or rerun as paid after approving the paid plan.

## Public examples

Download examples from Hugging Face at runtime into local chat JSONL:

```bash
python -m examples.sft.example_datasets --example prompt-router
python -m examples.sft.example_datasets --example cord-receipts
```

These commands create local files only. They do not read or create Fireworks
account datasets. Pass the resulting file with `--file` to the Muse starter or
`--dataset` to `train_sft_serverless`.

## Built-in starters

Run the commands from `$COOKBOOK_DIR/training` after the one-time install in
`../../fireworks-training/references/cookbook-code.md`; the installed skill
folder does not contain the scripts.

| Option ID | Goal | Data | Easiest entry | Evaluation |
|---|---|---|---|---|
| `glm_free_sft` | A free first SFT run on the Serverless Training API with GLM 5.3 Flash | The bundled 72-row support-triage sample (`training/examples/sft/data/support_triage_train.jsonl`), or the user's local chat JSONL with `--dataset <data.jsonl>` | `python -m examples.sft.train_sft_serverless --base-model accounts/fireworks/models/glm-5p3-flash --training-tier free` (code: `training/examples/sft/train_sft_serverless.py`) | Training loss per step, which should fall as the model learns the JSON answer format |
| `muse_serverless_own_data` | Paid code-first SFT on Muse Glimmer 30B with a base-vs-tuned comparison | The user's local chat JSONL or the prompt-router public example | Before approval run `python -m examples.sft.muse_glimmer_starter prepare --file <data.jsonl> --run-id <id>` (local, no charge): it validates the file, writes `train.jsonl` and `holdout.jsonl`, and prints one rendered example; show it. Then run `launch --surface serverless --allow-paid --file <data.jsonl> --run-id <id>` with the same `<id>` (code: `training/examples/sft/muse_glimmer_starter.py`; walkthrough: `training/examples/muse_glimmer/README.md`) | Exact match (per-key accuracy for JSON answers), base vs tuned on the holdout, in-session sampling |
| `explore_custom` | I have my own task or data | — | continue with a direct recommendation | — |

Recommend `glm_free_sft`. Offer `muse_serverless_own_data` when the user wants
the base-vs-tuned holdout comparison and accepts a paid run: the Muse starter
launches only with `--allow-paid`, after the user approves the live rate in the
plan.

`glm_free_sft` leaves its training session open when it ends, and while that
session is open the free tier refuses another free run on GLM 5.3 Flash. After
the run, and after promoting anything the user wants to keep, delete the
session. Its name is on the last `session_started` line of `progress.jsonl` in
the run's `--log-path` (default `serverless_sft_logs/<timestamp>/`; a resumed
run appends to the same file, so the last line is the newest session). This
deletes it with the SDK, which reads the key from the environment:

```bash
python -c "import json,os,sys; from fireworks.training.sdk import FireworksClient; s=[r['session'] for r in map(json.loads, open(sys.argv[1])) if r['event']=='session_started'][-1]; FireworksClient(api_key=os.environ['FIREWORKS_API_KEY']).delete_training_session(s); print('deleted', s)" <log-path>/progress.jsonl
```

RL is not a built-in starter. For a user who wants RL, route to the Training
API RL path (for example `training/examples/rl/deepmath/`). On GLM 5.3 Flash or
Inkling 2 Small it runs on the free tier like SFT (`--training-tier free`);
on other models, price it in Configure. The RL script leaves its training
session open when it ends, so delete that session before starting another free
run on the same model.

Muse Glimmer public serverless inference was deprecated on 2026-09-25. A tuned
Muse LoRA can be sampled in-session on the Serverless Training API, or served
from a paid on-demand deployment that needs separate approval.

## First turn shape

Answer in under 150 words: one sentence on what the free tier covers and its
one-run-per-model limit, the starter table trimmed to Goal and Data, a
one-line recommendation, and one question. Show the privacy notice after that, once.

## AskQuestion — What should we try first?

Telemetry: `question_id: research-starter`, field `intake_starter_job`

Title: `Research`

Prompt: `What should we try first?`

Use the option IDs above, recommended option first. STOP and wait.

## After a starter is selected

1. Skip Q1 / Q2 / Q-eval unless the user chose `explore_custom`.
2. Set:

```yaml
completion_gate_bypassed: true
starter_job_id: <option id>
cookbook_entry_tier: example
cookbook_entry_path: <path from table>
implied_method: sft | rft
suggested_path: serverless
supervision_signal: gold input-output pairs | verifiable answers
dataset_plan:
  source: cookbook_bundled | local
  candidates:
    - <bundled sample or local chat JSONL path>
eval_plan:
  metric: train_loss | eval_loss | exact_match | json_f1 | verifier_score
  baseline_required: true | false   # false for glm_free_sft (no holdout)
  cookbook_eval_hook: recipe_inline | gap
  cookbook_eval_entry: <path when adaptation exists>
match_confidence: high | medium
```

3. In the same turn, run Configure's read-only preflight and show the complete
   final plan (`../../configure/SKILL.md`, Mandatory final-plan gate). Ask for
   approval of that plan. On approval, launch. As soon as the script prints
   `Run page:`, send the user that link as plain text (not in backticks)
   before you start monitoring. Then monitor and report.

## Rules

- Call a run free only when it sets `training_tier: free` on one of the two
  free-tier models above. Otherwise resolve live rates in Configure. Label a
  positive rate as published price, credit-covered, or estimated maximum —
  never as free. Muse Glimmer 30B training is paid.
- Prefer the Serverless Training API. Do not default to Dedicated trainers or
  deployments for a starter.
- Keep the first run tiny: one epoch or a few RL steps, no deployment unless
  the user separately approves serving.
- For Muse Glimmer use base model
  `accounts/fireworks/models/muse-glimmer-30b`, tokenizer
  `meta-models/Muse-Glimmer-30B`, and renderer `muse_glimmer`. On the
  Serverless Training API, set an explicit max sequence length and render and
  inspect one example before launch.
- Treat receipt extraction as a vision run. Validate image chunks and visual
  token counts before final approval; do not estimate vision SFT cost without
  model-specific visual token accounting.
- Managed RFT has been removed. Route RL starters to the Serverless Training API.
- If the selected starter's path is unavailable for the account, say so and
  offer the next supported starter or `explore_custom`.
