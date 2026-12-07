# Getting started with Fireworks fine-tuning

*Source of truth: [Fine-tuning intro](https://docs.fireworks.ai/fine-tuning/finetuning-intro.md) · [Python SDK](https://github.com/fw-ai-external/python-sdk) · [firectl](https://docs.fireworks.ai/tools-sdks/firectl/firectl.md) — defer to the live docs and installed SDK for current calls/flags.*

The fastest path from a dataset to a deployed fine-tuned model: authenticate, pick a launch surface, run a minimal first SFT job, and check your quota.

## 1. Connect your account

Follow the [Fireworks quickstart](https://docs.fireworks.ai/getting-started/quickstart) to set up access. Select the training account explicitly with `client = Fireworks(account_id=account)`, where `account` is your training account ID. Verify access with `client.accounts.get()`.

## Which quickstart

Several Fireworks pages are called a quickstart. When the user says "the
quickstart", match it to their goal:

| Goal | Quickstart | Data |
| --- | --- | --- |
| Train a first model | [Serverless Training Quickstart](https://docs.fireworks.ai/fine-tuning/training-api/serverless.md#quickstart): RL on MATH level 5 with GLM 5.3 Flash at low reasoning effort; the [GLM 5.3 Flash quickstart](../../../training/examples/glm53_flash/README.md) adds an SFT run | Public MATH problems, downloaded by `prepare_math` |
| A free first SFT run | [Free Serverless Training](https://docs.fireworks.ai/fine-tuning/training-api/free-training): `python -m examples.sft.train_sft_serverless --base-model accounts/fireworks/models/glm-5p3-flash --training-tier free` (`training/examples/sft/train_sft_serverless.py`) | Included: a 72-row support-triage sample |
| Train a LoRA and serve it per token | Train with Serverless Training, then follow the [SMI steps](https://docs.fireworks.ai/serverless/specialized-model-inference/overview.md) to load and call it | The user's own chat JSONL, or a sample from **Sample datasets** in `../../research/references/cookbook-catalog.md` |
| Set up an account and an API key | [Serverless inference quickstart](https://docs.fireworks.ai/getting-started/quickstart.md) | None |

Use the row the user's words name (for example "serve it per token" or
"RL"). Otherwise use the Serverless Training Quickstart; the training docs
title that page "Quickstart". Do not ask first: say which quickstart and
dataset the plan uses, and end the plan with one line naming the other rows,
so the user can switch when approving. If the user names a base model, keep
it and say when the quickstart was written for another model. If that model
cannot run the chosen quickstart, use the closest row it can run and say why.
If the model has no Serverless Training (`hasServerless` is false in the
catalog), or the user asks for full-parameter training (Serverless Training is
LoRA only), no row fits. Plan the same task on Dedicated Training only when the
catalog flag for that method and mode is true: `rlLoraAvailable` (RL, LoRA),
`rlFullAvailable` (RL, full-parameter), `apiLora` (SFT, LoRA) or `apiFull` (SFT,
full-parameter). The mode is LoRA unless the user asks for full-parameter.
Otherwise say why, and offer another model: one on Serverless Training for
LoRA, or one with the matching Dedicated Training flag for full-parameter.

## 1. Training vs serving: which resource is which

"Serverless" and "dedicated" each name two different things on Fireworks: one
for **training**, one for **serving** (inference). Training on a surface does
not decide how the result is served. Always say the full name.

**Training** (pick one per run; see [overview](https://docs.fireworks.ai/fine-tuning/finetuning-intro.md)).
Managed fine-tuning (SFT, DPO, ORPO, RFT) no longer accepts jobs:

| Name | What it is | Use when | What it creates | Cost |
| --- | --- | --- | --- | --- |
| **Serverless Training** (Training API) | Your Python loop on a shared, always-on pooled trainer. LoRA SFT, DPO, RL, distillation, custom loops. GA. | Your own loop, in-session base-vs-tuned evaluation, RL | A session that lasts until explicit deletion or idle expiry, plus a model if you promote a checkpoint | Per token; in-session sampling is its own line |
| **Dedicated Training** (Training API) | Your loop on a provisioned trainer, plus provisioned deployments for rollouts or evaluation. [Request access](https://fireworks.ai/contact-training). | ORPO, full-parameter, a model outside the serverless pool, sustained runs, explicit resume or deployment control | Trainer job + any deployments; you delete them | Per GPU-hour while running |

**Serving** a model:

| Name | What it is | Serves | Cost |
| --- | --- | --- | --- |
| **Serverless inference** | Shared per-token endpoint | Selected base models | Per token |
| **Specialized Model Inference (SMI)** | Your LoRA on the shared serverless pool. Check the SMI page for access | LoRAs trained on a [supported base model](https://docs.fireworks.ai/serverless/specialized-model-inference/overview.md) | Per token at the base model's price |
| **On-demand deployment** (the docs also say "dedicated deployment") | GPUs reserved for your deployment; live merge (one LoRA) or multi-LoRA | Base models and your trained models | Per GPU-hour while replicas run, even idle; delete or scale to zero |

Rules that prevent the common mix-ups:

- A trained LoRA can be served per token on SMI when its base model is on the
  SMI list, its rank is within the limit, and it is not CMEK-encrypted,
  whichever training surface produced it. Any other LoRA needs an on-demand
  deployment.
- To compare base and tuned without paying for a deployment, sample inside a
  Serverless Training session.
- A Dedicated Training run can create deployments for rollouts. Those are
  on-demand deployments and bill until deleted.
- Never write bare "serverless" or "dedicated" in a plan. Write "Serverless
  Training", "serverless inference", "Dedicated Training", or "on-demand
  deployment".

The coding agent, UI, CLI, REST API, and Python SDK are interaction surfaces.
Use the path and method routing in `../../configure/SKILL.md`; serving is in
`deploy-and-troubleshoot.md`.

## 2. Preflight — verify before you create a job

Creating a job is protected, spend-gated work. Verify all of these first. A rejected create is almost always one of these prerequisites, not a platform bug:

```python
model = client.models.get("<MODEL_ID>", account_id="fireworks").model_dump()  # ID, not full path
print(model.get("supervisedLoraTunable"), model.get("useTrainingV2"))  # LoRA SFT supported?
```

**For a user who runs commands themselves (`firectl`):**

```bash
firectl whoami                               # signed in? (else: firectl signin)
firectl model get -a fireworks <MODEL_ID>    # model support
firectl quota list                           # GPU quota headroom (no SDK equivalent)
```

- **Model support:** confirm that the model supports your training method in the [fine-tuning guide](https://docs.fireworks.ai/fine-tuning/finetuning-intro.md).
- **Quota:** there is no SDK quota call. If `firectl` is installed, `firectl quota list` is a safe read-only check; otherwise ask the user to check quota in the dashboard when a create is rejected for capacity.
- **Upgrade an outdated CLI (when you use `firectl`):** if `firectl version` is behind the latest, run `sudo firectl upgrade`. An older CLI can send fields the backend has removed — e.g. 1.7.16 sends `gradient_accumulation_steps`, which **Training V2 rejects** (`InvalidArgument … deprecated and not supported by Training V2`).
- **Billing:** the account needs an active payment method on file. Without one, job create is rejected up front, and credits alone do not satisfy it. Add a payment method in the billing settings at https://app.fireworks.ai before your first job. Free-tier runs need one too (`PAYMENT_METHOD_REQUIRED`).
- **Full model path:** always pass the full base-model path `accounts/fireworks/models/<MODEL_ID>`, never a bare name. A bare name resolves against your own account, so the public base model fails to resolve when your acting account is not `fireworks`.
- **Quota vs billing are different gates:** quota is a GPU ceiling; billing is a payment-method / spend control. Check both.

Only after these pass, show the complete resolved plan and receive explicit confirmation before creating a training session or trainer.

## 3. Minimal first SFT job

Datasets use the OpenAI-compatible chat format — JSONL, one example per line, a `messages` array (min 3 examples). → see `references/choose-method.md`.

The agent runs SFT on the Training API from a local JSONL file: the
`sft_loop` recipe with `serverless=True`
(`training/examples/sft/train_sft_serverless.py`), or the raw loop in
`training-api.md#quick-reference-serverless-sft`. For a Managed migration,
use the original training and evaluation files.

For a free first run, use `train_sft_serverless.py` with
`--base-model accounts/fireworks/models/glm-5p3-flash --training-tier free`.
For a Muse Glimmer starter run, use
`training/examples/sft/muse_glimmer_starter.py`. Pass `--surface serverless`
when running `plan` or `launch` with local data. Muse Glimmer training is paid:
`launch` needs `--allow-paid`, after the user approves the live rate.

- **Always** verify the base model supports LoRA SFT (`supervisedLoraTunable`) first.
- Never infer a free training tier from model size. Only GLM 5.3 Flash and
  Inkling 2 Small have one, on Serverless Training with `training_tier="free"`
  ([free tier page](https://docs.fireworks.ai/fine-tuning/training-api/free-training)).
  For other models, read the live [pricing page](https://fireworks.ai/pricing).

## 4. Check your quota

Quota is read with `firectl` (read-only) or in the dashboard; the SDK has no quota call.

```bash
firectl quota list      # GPU quotas, rate limits, spend limit, usage
```

- On-demand GPU quota is a **ceiling on concurrent GPUs — not a reservation**; you pay only for what runs, capacity isn't held.
- A **monthly spend limit** pauses all usage when hit. Need more GPUs → [contact Fireworks](https://fireworks.ai/company/contact-us).

## First-successful-job checklist

- [ ] The client is built for the intended account (`client.accounts.get()`; `firectl whoami` for the user).
- [ ] Local dataset passes validation (valid JSONL, every line has `messages` with `role`+`content`).
- [ ] The training loop finishes and reports training loss in its run log.
- [ ] Output model exists with `kind` `HF_PEFT_ADDON` (`client.models.get(...)`; `firectl model list` for the user).
- [ ] Serve it (SMI when SMI supports the adapter, otherwise on-demand) and get a sensible completion → `references/deploy-and-troubleshoot.md`.

> Wrong text learned or assistant turn ignored? Use Render Samples and `renderer-verification.md`.
> For multimodal jobs, image-bearing records include ordered `rendered_chunks`,
> an `image_count`, and the number of visual tokens contributed by each image.
> Image ranges appear as explicit `<image … visual tokens>` markers rather than
> blank tokenizer output; the artifact intentionally does not duplicate source
> image bytes or asset locations.
