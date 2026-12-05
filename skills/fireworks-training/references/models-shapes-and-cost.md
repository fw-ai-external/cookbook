# Models, training shapes & cost

*Source of truth: [Models and method support](https://docs.fireworks.ai/fine-tuning/models.md), [Training shapes](https://docs.fireworks.ai/fine-tuning/training-api/training-shapes.md), and [pricing](https://fireworks.ai/pricing). These are generated live; always defer to them over anything written here.*

How to choose a base model + training shape, and reason about cost. **Always confirm against the live catalog and pricing page — model lists and prices change.**

## Training shapes

A **training shape** is a pre-configured GPU + model profile bundled into one reference ID, so you don't hand-author hardware. Picking a shape ID is usually the only shape-specific value you set.

Locked by the shape (not user-overridable): `acceleratorType`, `acceleratorCount`, `nodeCount`, `maxSupportedContextLength`, trainer image, linked deployment shape. You still set: `base_model`, `lora_rank`, `lora_alpha`, `learning_rate`, `display_name`, replica counts.

**Pick one:** find your base model in the catalog, confirm the supported method and surface, then pick the compatible shape for LoRA or full-parameter work. Pass the full path, for example `accounts/fireworks/trainingShapes/qwen3p5-9b-256k`. Live catalog: https://docs.fireworks.ai/fine-tuning/models.md

Set the selected shape on the recipe's trainer configuration. See [Training shapes](sdk-shapes.md) for an example.

## Supported base models

Eligibility is specific to model, method, tuning mode, surface, and training shape. Confirm support in the live Models matrix before launch. The set is generated from the registry; do not hardcode a family list. Live: [tunable text](https://app.fireworks.ai/models?filter=LLM&tunable=true) · [vision](https://app.fireworks.ai/models?filter=vision&tunable=true) · [method-support matrix](https://docs.fireworks.ai/fine-tuning/models.md)

**Look up model IDs; never guess them.** Fetch the catalog as JSON from
https://docs.fireworks.ai/training-catalog.json, the same data the Models page
shows. Each entry in `models` has:

| Field | Meaning |
|---|---|
| `id` | Pass as `accounts/fireworks/models/<id>` |
| `model` | Display name |
| `hasServerless`, `serverlessCtx` | On Serverless Training (LoRA only), and its max sequence length in tokens |
| `apiLora`, `apiFull` | LoRA or full-parameter on Dedicated Training |
| `rlLoraAvailable`, `rlFullAvailable` | RL in that mode on Dedicated Training (a training shape with a validated rollout deployment). `apiLora` or `apiFull` alone doesn't mean RL works |
| `dedicated[].shape` | Dedicated training shape IDs, passed as `accounts/fireworks/trainingShapes/<shape>` |

Match the user's model by `model` or `id`, then show the full ID in the plan.
Parse the JSON and select the entry; don't grep the file. In each entry the
serverless fields come after the long `dedicated` list, so the lines next to a
model's name belong to the model before it:

```bash
curl -s https://docs.fireworks.ai/training-catalog.json | python3 -c '
import json, sys
want = sys.argv[1].lower()
if want.startswith("accounts/fireworks/models/"):  # other accounts are not in the catalog
    want = want.split("/", 3)[-1]
hits = [m for m in json.load(sys.stdin)["models"] if want in (m["id"].lower(), m["model"].lower())]
if not hits:
    sys.exit("No training catalog entry for " + sys.argv[1] + ". The catalog lists only Fireworks base models (accounts/fireworks/models/...).")
for m in hits:
    keys = ("id", "model", "hasServerless", "serverlessCtx", "apiLora", "apiFull", "rlLoraAvailable", "rlFullAvailable")
    print({k: m.get(k) for k in keys}, [d["shape"] for d in m.get("dedicated", [])])' "GLM 5.3 Flash"
```

When it prints no entry, tell the user the model is not in the training
catalog instead of guessing.

## Context length & LoRA configuration

Each shape exposes `max_supported_context_length`. A catalog-level model maximum may come from a shape that does not support the selected method or tuning mode. For a job, use the maximum context length of a compatible shape. Set `max_context_length` or inherit it from that shape. `lora_rank=0` means full-parameter; a positive integer means LoRA. Cookbook recipes default `lora_alpha` to `32`; set another integer to override the scaling factor. `None` delegates alpha selection to the trainer backend.

Cookbook-managed services provision trainer capacity with
`max_lora_rank=lora_rank`; each `create_training_client` call supplies the
actual `lora_rank` and `lora_alpha` used by that adapter's `CreateModel`.

## GPU classes

The platform maps GPU class + count to the model — **let it**. Larger/MoE → more or larger accelerators + multi-node; small dense → fewer. Types across training/serving: **H200, B200, B300, GB300** (H100/A100 for some). The shape owns this.

## Pricing model

**Per training token** — Serverless Training API work. **Read current rates from the live [pricing page](https://fireworks.ai/pricing)** rather than trusting a hardcoded table.

**Runtime-priced resources** — dedicated Training API resources follow current pricing. Dedicated trainers and deployments use GPU-hour rates and are metered by runtime. Never claim a free RFT tier unless the live pricing page explicitly shows one.

**Inference:** serverless per-token; dedicated per GPU-hour.

### GPU-hour vs per-token + utilization
Naive per-token billing grows badly for multi-turn (every turn re-prefills). Fireworks dedicated uses session-affinity routing to reuse KV cache across turns. GPU-hour bills wall-clock GPU time regardless of throughput, so **utilization is the lever** — saturate the GPU. See [Multi-turn cost comparison](https://docs.fireworks.ai/fine-tuning/multi-turn-cost-comparison.md).

## Estimating cost before a run

Estimate the spend surface before protected work; label uncertainty rather than implying false precision, and link the [pricing page](https://fireworks.ai/pricing) instead of hardcoding rates:
- **Training** scales with base model, billing mode, train tokens, and epochs, times the number of candidate runs (each hyperparameter-grid cell is a separate run). LoRA SFT is token-billed.
- **Inference / eval** scales with model, sample count, average input + output tokens, and number of passes.
- **Deployment** scales with the shape/accelerator, replica count, and uptime; on-demand bills per GPU-second until torn down (include any validation-deployment uptime).
- If a required rate or shape is unknown, label that line unknown rather than guessing.

### Worked cost example (formula + live rates)

Give a real range, not a wall of "unknown." Read current rates live; the arithmetic is:

```text
train_tokens = rows × avg_tokens × epochs        # × turns/2 if reasoning/thinking traces are unrolled
train_cost   = train_tokens / 1e6 × rate_per_1M  # LoRA SFT rate for the model's size tier/mode
deploy_cost  = days × 24 × gpu_count × $/GPU-hr  # reduce for scale-to-zero / partial uptime
```

- **GPU count is platform-resolved but boundable:** small dense models (≤~14B) serve on ~1 GPU. State the assumption and give a range instead of writing "unknown."
- **Deployment usually dominates.** A week of idle-but-up on-demand serving costs far more than a small LoRA SFT (training is often cents; a week on one GPU is hundreds to low-thousands of dollars). Uptime is a customer choice — call it out and recommend scale-to-zero/teardown.

## Critical rules

- **Let the platform map GPU → model** (don't override accelerator/count/node).
- **Use the full shape path** and let the SDK pin the version.
- **Use a compatible shape's context** — read the selected method and tuning mode's `max_supported_context_length`, not the model-level maximum.
- **Always check the live catalog + pricing** — generated from the live registry; they change.
- **Billing-aware:** use the current pricing page for the selected Training API infrastructure; label unknown rates rather than generalizing.
