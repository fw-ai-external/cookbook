<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://docs.fireworks.ai/brand-v2/logos/Fireworks_Logo_Lockup_Core_White_RGB.svg">
  <img src="https://docs.fireworks.ai/brand-v2/logos/Fireworks_Logo_Lockup_Core_Ember_RGB.svg" width="216" alt="Fireworks">
</picture>

# Fireworks AI Cookbook

[![Cookbook version on PyPI](https://img.shields.io/pypi/v/fireworks-training-cookbook.svg?label=PyPI)](https://pypi.org/project/fireworks-training-cookbook/)

Training loops and worked examples for RL (GRPO, IGPO, SAO/PPO), preference
optimization (DPO, ORPO), SFT, distillation and embedding fine-tuning on
[Fireworks](https://fireworks.ai). Full docs: [Training API](https://docs.fireworks.ai/fine-tuning/training-api/introduction).

## Quick Start

Use Python 3.11 or newer. Install the released recipes and utilities from PyPI:

```bash
python -m pip install --upgrade fireworks-training-cookbook
```

Python imports remain `training.*`. The cookbook uses calendar versions and is
released separately from the `fireworks-ai` SDK. See the
[installation and migration guide](https://docs.fireworks.ai/fine-tuning/training-api/cookbook/overview#installation)
for pinned releases and updating an existing checkout.

To edit recipes or run examples from a source checkout:

```bash
git clone https://github.com/fw-ai-external/cookbook.git
cd cookbook/training
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
```

See [`training/README.md`](./training/README.md) for recipes and examples.

## For AI Agents

These skills bring Fireworks training know-how into compatible AI agents through
progressive disclosure. Each entry point loads only the workflow guidance
needed for the task, then follows linked Fireworks documentation and runnable
cookbook examples when deeper detail is needed. The skill set provides **research**, **configure**, **debug**, and
**migrate-tinker** workflows.

| Skill | What it does | Try |
|---|---|---|
| [Research](skills/research/SKILL.md) | Helps decide whether training is the right intervention. It gathers the task, data, evaluation criteria, and constraints, then recommends a method and the closest runnable cookbook entry. It does not launch training. | *"Which cookbook entry fits prompt routing to small vs big models?"* |
| [Configure](skills/configure/SKILL.md) | Turns a training goal into an executable plan for SFT, DPO, ORPO, RL, or distillation on serverless or dedicated Training API setups. It validates inputs, estimates cost, and supports running, monitoring, evaluation, deployment, resume, and teardown. It shows the complete plan and asks for approval before spend or mutation. | *"SFT qwen3-8b on my JSONL. Show the plan, but do not start yet."* |
| [Debug](skills/debug/SKILL.md) | Diagnoses stuck, failed, slow, or low-quality training runs. It gathers runtime evidence, classifies the failure, suggests the safest next action, and does not retry or mutate resources without approval. | *"My job is stuck RUNNING at 0%."* |
| [Migrate Tinker](skills/migrate-tinker/SKILL.md) | Ports a Tinker SDK or cookbook loop to native Fireworks clients, data types, sampling, checkpoints, and cleanup while preserving the experiment. | *"Migrate this Tinker loop to Fireworks, preserving its loss and token masks."* |

### Claude Code

```bash
claude plugin marketplace add fw-ai-external/cookbook
claude plugin install fireworks-training@fw-ai-cookbook
```

### Cursor

```bash
npx --yes skills add fw-ai-external/cookbook -g \
  -s fireworks-training -s research -s configure -s debug -s migrate-tinker -a cursor -y
```

### Codex

```bash
npx --yes skills add fw-ai-external/cookbook -g \
  -s fireworks-training -s research -s configure -s debug -s migrate-tinker -a codex -y
```

The repository also includes [`.codex-plugin/plugin.json`](.codex-plugin/plugin.json)
for packaging the skill set as a Codex plugin. The skills use portable Agent
Skills Markdown and can be consumed by other compatible agents. The commands
above cover the three validated installation paths. `firectl` may still require
mutating commands to be run manually in the user's terminal when its AI-agent
safety guard is active.

## Repository Structure

```
training/           Training API cookbook (primary surface)
  recipes/          One training loop per file; fork to change the algorithm
  utils/            Pieces recipes assemble: config, data, losses, rollout, metrics
  examples/         Task code + one recipe call (dedicated and serverless twins)
eval/               Reproducible evaluation packages and benchmark adapters
skills/             Research, configure, debug and Tinker migration workflows
case-studies/       Inference, retrieval and coding-agent applications
  training/         Separately packaged training studies and notebooks
```

## Application case studies

[Training case studies](case-studies/training/README.md) include end-to-end notebooks and recorded evaluations.

Inference and agent applications live under [`case-studies/`](./case-studies/README.md):
[Advisor](./case-studies/advisor/README.md) adds a second-opinion code reviewer,
and [Voyage AI retrieval](./case-studies/voyage-ai/README.md) combines embeddings
with vector search and reranking. These applications have their own setup and
are separate from the training package installed from PyPI.

## Evaluations

- [`eval/healthbench_professional/`](./eval/healthbench_professional/) — run
  OpenAI's HealthBench Professional through Harbor, preserve exact Fireworks
  input/output token IDs and behavior-policy logprobs, and export validated
  trajectories for RL workflows.

## Contributing

See the [Contribution Guide](./Contribution.md).

## Support

- [Documentation](https://fireworks.ai/docs)
- [Discord](https://discord.gg/9nKGzdCk)
- [Open an issue](https://github.com/fw-ai-external/cookbook/issues/new)
