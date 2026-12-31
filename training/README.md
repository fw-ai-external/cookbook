# Fireworks Training Cookbook

[![Cookbook version on PyPI](https://img.shields.io/pypi/v/fireworks-training-cookbook.svg?label=PyPI)](https://pypi.org/project/fireworks-training-cookbook/)

Training loops for RL, preference optimization, SFT and embedding fine-tuning
on [Fireworks](https://fireworks.ai). Full docs: [Training API](https://docs.fireworks.ai/fine-tuning/training-api/introduction).

New here? The [Muse Glimmer mini cookbook](examples/muse_glimmer/README.md)
runs a free first fine-tune on preloaded example data in about 10 minutes.

## Versioned installations

Applications can depend on `fireworks-training-cookbook==<version>` from
[PyPI](https://pypi.org/project/fireworks-training-cookbook/) instead of a Git
URL. Imports remain `training.*`.
GitHub tag `cookbook-v2026.10.26.1` maps to version `2026.10.26.1` (an
illustrative version; select an available version from PyPI).

## Layout

The tree is layered so each kind of change has one home:

```
recipes/              One file per training loop; fork to change the algorithm
recipes/experiment/   Loops not yet stable (serverless async RL, SAO/PPO)
utils/                Reusable pieces recipes assemble: config, data, losses,
                      rollout helpers, metrics (structured, per step)
examples/             Task code + one recipe call; no loop logic
  muse_glimmer/        Free first fine-tune walkthrough (serverless SFT)
  glm53_flash/         GLM 5.3 Flash quickstart (serverless SFT and RL)
  skill_to_weights/    Skill file → LoRA (SFT or OPD) → promote + SMI deploy
  sft/ dpo/ orpo/ embedding/ distillation/
  rl/                 deepmath (text) · visual_toolbench (vision) ·
                      frozen_lake (multi-turn env) · multihop_qa (IGPO) ·
                      experiment/sao
  harbor_rl/          Sandboxed agentic RL: tasks/ × harnesses/ over tito/
  tools/              Standalone checkpoint, promotion and trainer utilities
  archive/            Deprecated examples, kept importable; do not extend
renderer/             Chat renderers
tokenization/         Fast tokenizer builders and shared segment encoding
datasets/             Lightweight dataset validation and image geometry checks
tests/                Unit and smoke tests
```

Inside an example folder, `train_<task>.py` runs on a dedicated trainer +
deployment and `train_<task>_serverless.py` on the shared serverless pool with
the same task code. A new task belongs in `examples/`; a new objective in a
forked recipe; anything two recipes need in `utils/`.
Dataset checks shared with preflight validation belong in `datasets/`, which
stays independent of the renderer registry and training runtime.

For a dedicated DiMuon LoRA trainer, see the [DiMuon example](examples/dimuon/README.md),
which exercises explicit optimizer selection and checks one update numerically.

## Recipes

New to reinforcement learning? [RL 101](https://docs.fireworks.ai/fine-tuning/rl-101) walks through four attempts at a restaurant booking and shows how their scores guide a model update. Watch the captioned video or read the illustrated guide.

| Recipe | File | What it does |
| --- | --- | --- |
| GRPO | `recipes/rl_loop.py` | Synchronous on-policy RL; trainer's built-in GRPO loss clipped against rollout logprobs. IGPO runs here via `prepare_batch_fn` |
| Async GRPO | `recipes/async_rl_loop.py` | Same update with rollout/train overlap and bounded staleness |
| Distillation / OPD | `recipes/distillation_loop.py` | On-policy distillation from a frozen teacher's token scores |
| SDFT | [Customer guide](docs/sdft.md) | Maintained in the external Fireworks Tinker-Cookbook fork |
| DPO | `recipes/dpo_loop.py` | Preference optimization with cached reference logprobs |
| ORPO | `recipes/orpo_loop.py` | Odds-ratio preference optimization; no reference model |
| SFT | `recipes/sft_loop.py` | Response-only cross-entropy; `serverless=True` uses the shared pool |
| Embedding | `recipes/embedding_loop.py` | In-batch InfoNCE on `(query, positive)` pairs |
| SAO / PPO (experimental) | `recipes/experiment/ppo_value_head_loop.py` | Actor-critic with a value-head critic; see [`examples/rl/experiment/sao/`](examples/rl/experiment/sao/) |
| Serverless async RL (experimental) | `recipes/experiment/async_rl_loop_serverless.py` | Async GRPO on the shared LoRA pool |

Sync RL collects and trains one complete batch; async RL sends currently ready
groups together. Both wait for every backward before one optimizer update.
`prompt_groups_per_step` defines optimizer membership;
remove the old `pipeline_chunks_per_step` field. See the skills for
[losses](../skills/fireworks-training/references/rl-custom-loss.md) and
[metrics](../skills/fireworks-training/references/async-rl-metrics.md).

To train another RL objective, fork a recipe and replace its loss implementation;
see [`rl-custom-loss.md`](../skills/fireworks-training/references/rl-custom-loss.md).
Optional reference KL uses [`utils/rl/reference.py`](utils/rl/reference.py):
LoRA scores the frozen base with adapters disabled on its trainer;
full-parameter tuning scores a separate frozen base-model inference deployment.
Reference setup and scoring stay outside both stock loops.

## Case studies

See the [separate training case studies](../case-studies/training/README.md) for end-to-end notebooks and recorded results.

## Getting started

Use Python 3.11 or newer. For released `training.*` recipes and utilities:

```bash
python -m pip install --upgrade fireworks-training-cookbook
```

For the runnable notebooks and examples below, clone the source and install it
in editable mode:

```bash
git clone https://github.com/fw-ai-external/cookbook.git && cd cookbook/training
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .                      # installs the SDK and recipe dependencies
python -m training.examples.sft.train_sft --help
```

The `eval` and `dev` extras install `eval-protocol==0.3.33` from PyPI,
which supports the tested LiteLLM 1.105.0 release.

Each recipe's `Config` dataclass documents its fields. Trainer-only recipes
(SFT, DPO, ORPO, embedding) can leave `TrainerConfig()` empty so the backend
picks a shape. A new dedicated rollout deployment (RL or distillation) needs
a deployment shape from the validated training profile or an explicit versioned
override. See [Training shapes](../skills/fireworks-training/references/sdk-shapes.md).
Weight sync, shapes, HSDP replicas,
reservations and distillation teachers are covered by the
[skills](../skills/GETTING-STARTED.md) and the
[configuration reference](https://docs.fireworks.ai/fine-tuning/training-api/cookbook/reference).

## Tests

```bash
uv pip install -e ".[dev]"
pytest tests/
```


### SDFT

SDFT is maintained in the [Fireworks Tinker-Cookbook fork](https://github.com/fw-ai-external/tinker-cookbook).
See the [customer guide](docs/sdft.md) for where to start.
