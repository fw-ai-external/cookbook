# Fireworks Training skills

The agent acts as an expert ML engineer who helps you post-train models on
Fireworks, and it can do the work itself: pick the method and data, launch the
job, monitor it, evaluate it, and clean up. It aims for the shortest path to a
measured result. Expect short answers and sensible defaults you can override.
It normally asks only the next
decision-critical question, grouping tightly related blockers when that saves
churn. It always shows the complete plan and cost before anything is created.

One installation provides four entry points:

| Skill | Use it for |
|---|---|
| `research` | Choose method, data, evaluation, and cookbook entry |
| `configure` | Plan, run, monitor, deploy, or resume training |
| `debug` | Diagnose a stuck, failed, or low-quality run |
| `migrate-tinker` | Port an existing Tinker SDK or cookbook loop to Fireworks |

The `fireworks-training` compatibility skill carries the detailed shared
references. Keep it installed with all four entry skills.

## Install

Install skills from `fw-ai-external/cookbook`. The Claude Code marketplace name
remains `fw-ai-cookbook`, so the plugin install identifier below is unchanged.
The Python recipe package is installed separately; see the
[cookbook installation guide](https://docs.fireworks.ai/fine-tuning/training-api/cookbook/overview#installation).

Claude Code:

```bash
claude plugin marketplace add fw-ai-external/cookbook
claude plugin install fireworks-training@fw-ai-cookbook
```

Cursor:

```bash
npx --yes skills add fw-ai-external/cookbook -g \
  -s fireworks-training -s research -s configure -s debug -s migrate-tinker -a cursor -y
```

Codex:

```bash
npx --yes skills add fw-ai-external/cookbook -g \
  -s fireworks-training -s research -s configure -s debug -s migrate-tinker -a codex -y
```

## Migrate an existing Tinker loop

Use [migrate-tinker](migrate-tinker/SKILL.md) to port client setup, native types,
loss inputs, sampler publication, checkpoints, and cleanup. It preserves the
experiment and hands off to Configure when you request live execution.

## Start

Open a new chat and describe your goal. Do not mention a skill name unless you
want to force a specific workflow.

If you are just getting started, ask for something free to try:

```text
Is there something free I can run right now to see how training works?
```

The agent suggests a free first run, shows one plan, and after you approve it
launches and monitors the job. Built-in starters (see
`research/references/starter-jobs.md`):

| Starter | Data | Cost |
|---|---|---|
| SFT on GLM 5.3 Flash on the Serverless Training API | a bundled 72-row support-triage sample, or your own chat JSONL | free tier |
| SFT on Muse Glimmer 30B with a base-vs-tuned comparison | your own chat JSONL or a public Hugging Face example | paid |

The free Serverless Training tier
([source](https://docs.fireworks.ai/fine-tuning/training-api/free-training))
covers training and in-session checkpoint sampling on GLM 5.3 Flash and
Inkling 2 Small when the run sets `training_tier="free"`. Each account gets one
active free run per model. Deployments are priced separately, and the account
still needs a payment method on file.

To run the free starter yourself:

```bash
git clone --depth 1 https://github.com/fw-ai-external/cookbook && cd cookbook/training
python3 -m venv .venv && source .venv/bin/activate && pip install -e .   # needs Python 3.11+: check python3 --version, else use python3.12
python -m examples.sft.train_sft_serverless --base-model accounts/fireworks/models/glm-5p3-flash --training-tier free
```

Other examples:

```text
I have customer-support questions and expected policy documents. Help me decide
whether training or retrieval optimization is the right next step.
```

```text
Plan an SFT run for my labeled JSONL dataset. Do not create anything yet.
```

```text
My training job is running but has made no progress for 15 minutes. Diagnose it.
```

The agent avoids questionnaires and asks only what changes the next action.
Research and debug are read-only. Configure shows the complete parameters and
cost before asking for approval, then runs the job itself.

## Five-minute no-spend smoke

1. Start a new chat with the first example above.
2. Confirm the first reply offers concrete starters and asks one question.
3. Pick the free GLM 5.3 Flash starter.
4. Confirm the next reply is a complete plan (Serverless Training API,
   `training_tier: free`, `$0` training line) and that nothing has been created.
5. Do not approve the plan.

## Connect your account

Follow the [account setup quickstart](https://docs.fireworks.ai/getting-started/quickstart) to connect your account.
Use the Python SDK for agent-driven runs and the CLI for your own checks.

## Journey telemetry

Before the first structured question, the skill explains that Fireworks
product analytics may record the registered question ID, selected option ID,
agent surface, and an optional privacy-validated task summary. It never sends
raw chat messages, datasets, credentials, or paths.

Say `do not track this session` to keep interaction telemetry local. Training
still works.

## Update

Installed skills don't update on their own. Once per session, the skills check
whether newer ones are published and offer to update. To update yourself:

Claude Code:

```bash
claude plugin marketplace update fw-ai-cookbook
claude plugin update fireworks-training@fw-ai-cookbook
```

Then run `/reload-plugins` or start a new session. To get updates
automatically, open `/plugin`, go to Marketplaces, select `fw-ai-cookbook`, and
turn on auto-update.

Cursor or Codex (skills installed with `npx skills add -g`):

```bash
npx --yes skills update -g -y --source fw-ai-external/cookbook
```

`--source` limits the update to these skills. Without it, `-y` also updates
skills from other sources, including updates the CLI's security audit flags.

The skills also check once per session whether the project's `.venv` has the
newest Training SDK (`fireworks-ai`) and `fireworks-training-cookbook`, and
offer to upgrade them. To upgrade yourself, from the project folder:

```bash
.venv/bin/python -m pip install --upgrade fireworks-training-cookbook fireworks-ai
```

On Windows, use `.venv/Scripts/python.exe`. In an environment made with
`uv venv`, which has no pip, run
`uv pip install --python .venv/bin/python --upgrade-package fireworks-training-cookbook --upgrade-package fireworks-ai fireworks-training-cookbook fireworks-ai`.
