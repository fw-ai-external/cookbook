# Skill to weights

Move a short skill file from the system prompt into LoRA weights with the
Fireworks Training API, then promote and load the adapter onto serverless
inference (SMI) so the model id survives the training session.

- **Caveman SFT**: base 12% → trained 73% (prompted ceiling 61%)
- **Caveman OPD**: base 12% → trained 62%
- **PEP 8 SFT**: base 61% → trained 84% (prompted ceiling 94%)
- **PEP 8 OPD**: base 61% → trained 73%

Pass rates on 16 held-out cases × 4 draws (64 replies). GLM-5.3 Flash, LoRA
rank 16, 48 optimizer steps. A reply passes only when every check passes.

![SFT vs distillation pass curves](media/sft_vs_opd.png)

![Loss curves](media/loss_curves.png)

## Dataset

Public on [Hugging Face](https://huggingface.co/datasets/sinan-fireworks/skill-to-weights)
(pending transfer into the `fireworks-ai` org).

| File | Rows | Role |
|---|---:|---|
| `pep8/cases.jsonl` | 40 | 24 train / 16 test prompts + labels |
| `pep8/sft_train.jsonl` | 76 | chat SFT rows (neutral system, no skill text) |
| `caveman/cases.jsonl` | 40 | 24 train / 16 test |
| `caveman/sft_train.jsonl` | 57 | chat SFT rows |

`prepare_data.py` downloads an immutable revision and checks SHA-256 and row
counts against the pins in `FILES`.

## Training setup

| Setting | Value |
|---|---|
| Base model | `accounts/fireworks/models/glm-5p3-flash` |
| Tokenizer / renderer | `zai-org/GLM-5.3-Flash` / low-effort GLM-5.3 |
| Methods | serverless `sft_loop`, or on-policy distillation |
| LoRA | rank 16 |
| Steps | 48 × batch 4 |

SFT trains on skill-prompted replies that already passed every check, with the
skill removed from the training prompt. OPD freezes a step-0 teacher that sees
the skill and updates a student that never does.

## Public quick start

```bash
git clone --depth 1 https://github.com/fw-ai-external/cookbook.git
cd cookbook/training
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
pip install pycodestyle   # pep8 grader only

export FIREWORKS_API_KEY=fw_...
python -m training.examples.skill_to_weights.prepare_data --skills pep8

python -m training.examples.skill_to_weights.train \
  --skill pep8 --method sft --output-model-id skill-pep8-sft --deploy
```

`--deploy` (default) runs `firectl model load-lora … --serverless --wait` after
promotion so the model is callable on serverless inference. Use `--no-deploy` to
promote only. If the session already expired, load an existing model with:

```bash
python -m training.examples.skill_to_weights.deploy_smi --model-id skill-pep8-sft
```

## Evaluate on SMI

```bash
python -m training.examples.skill_to_weights.eval \
  --skill pep8 --tuned-model skill-pep8-sft
```

Scores three policies on the held-out cases: base (no skill), base + skill, and
the tuned adapter under the neutral prompt.

## Agent summary

`train` always prints a parseable block:

```text
--- agent summary ---
skill: pep8
method: sft
promoted_model: accounts/<acct>/models/skill-pep8-sft
smi_status: READY
inference: POST https://api.fireworks.ai/inference/v1/chat/completions
  json: {"model": "accounts/<acct>/models/skill-pep8-sft", "messages": [...]}
--- end agent summary ---
```

## Results (measured)

| Policy | Caveman | PEP 8 |
|---|---:|---:|
| Base, no skill | 8 (12%) | 39 (61%) |
| Base + skill | 39 (61%) | 60 (94%) |
| Cookbook SFT, no skill | 47 (73%) | 54 (84%) |
| On-policy distillation, no skill | 40 (62%) | 47 (73%) |

SFT beat the prompted model on caveman and came within 10 points of it on PEP 8.
Distillation learned both skills but less than SFT. Each row is one run on a
small holdout, so a few points either way is within run-to-run variation.

## Offline tests

```bash
cd training
python -m pytest -q examples/skill_to_weights/tests
```
