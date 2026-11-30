# DiMuon on a dedicated LoRA shape

This minimal example creates a DiMuon model, runs one cross-entropy
forward/backward and optimizer step, and verifies finite results and changed
token scores. It uses the public SDK directly to demonstrate optimizer selection.
It does not provision an inference deployment.

## Prerequisites

- `fireworks-ai>=1.2.40,<2`, exposing `DimuonOptimizerConfig` and `DimuonParams`.
  Install the cookbook's declared dependencies before running this example.
- Your usual Fireworks SDK authentication configured.
- Access to a dedicated **LoRA** training shape and a trainer image
  supporting `create_model.optimizer_config` and `optim_step.optimizer_params`.
  The control plane must support the public trainer-job `training_config.optimizer` field.
  The same shape can launch either optimizer; the choice is fixed per trainer.
- A model, tokenizer, and rank compatible with that shape. Prefer an immutable
  shape version. This example deliberately has no default model or shape.

Run from the cookbook root, substituting your resource names:

```bash
python -m training.examples.dimuon.train \
  --base-model accounts/YOUR_ACCOUNT/models/YOUR_MODEL \
  --training-shape accounts/YOUR_ACCOUNT/trainingShapes/YOUR_SHAPE/versions/VERSION \
  --rank 32 \
  --optimizer dimuon \
  --tokenizer-model YOUR_TOKENIZER
```

This starts a paid dedicated trainer and deletes a trainer created by this run
when the service closes. To attach to an existing trainer, add
`--trainer-job-id JOB_ID`; reattached trainers are not deleted. A successful run
prints `max_logprob_delta > 0` and optimizer metrics. No region is inferred or
hard-coded; placement stays with the control plane.

## Compare all three selection modes

Run the same command with `--optimizer dimuon`, `--optimizer adamw`, and with
`--optimizer` omitted. The omitted case sends no `optimizer_config` on model
creation and uses `AdamParams`, preserving the AdamW default. The explicit AdamW
case sends `AdamOptimizerConfig`. All three execute the same numerical smoke.
Each run creates a trainer on the same shape. The example translates the CLI
choice into a typed SDK `optimizer` at provisioning; model creation inherits it.
The SDK serializes the family into the trainer API's `training_config.optimizer` string and the
model API's `optimizer_config` object. These are wire details, not two user
settings. Omitted selection leaves both fields absent and defaults to AdamW.
The shared shape is never modified. Reattaching checks the persisted
`training_config.optimizer` against the requested family (AdamW when omitted).
The typed field is authoritative: missing or empty values on legacy jobs mean
AdamW, and optimizer flags in legacy `extra_args` are ignored. A mismatch fails
before model creation; reattachment never changes the trainer's optimizer.

## One choice across the lifecycle

| Layer | Setting |
| --- | --- |
| Trainer creation | `from_firetitan_config(..., optimizer=sdk.DimuonOptimizerConfig())` |
| Model creation | Inherits the trainer choice; explicit typed `optimizer=` must match |
| Each optimizer step | `sdk.DimuonParams(learning_rate=..., beta1=...)` |

```python
from contextlib import closing
from fireworks.training import sdk

with closing(sdk.FiretitanServiceClient.from_firetitan_config(
    base_model=base_model,
    training_shape_id=training_shape,
    max_lora_rank=32,
    optimizer=sdk.DimuonOptimizerConfig(),
    create_deployment=False,
    cleanup_trainer_on_close=True,
)) as service:
    # Managed model clients inherit the trainer's optimizer. An explicit model
    # optimizer is also accepted, but must match the trainer.
    client = service.create_lora_training_client(
        base_model,
        rank=32,
    )
    client.forward_backward(batch, "cross_entropy").result()
    client.optim_step(optim_params=sdk.DimuonParams(learning_rate=1e-3, beta1=0.9)).result()
```

`beta1` controls DiMuon momentum. `beta2`, `eps`, and `weight_decay` are
Adam-specific and rejected. The SDK sends DiMuon under `optimizer_params`;
Adam continues to use `adam_params`. Exactly one field may be sent per step.
Omitting optimizer selection at trainer creation preserves the AdamW default.

DiMuon requires LoRA A/B matrices with all adapter categories enabled, no DoRA,
and no projection head. Dedicated DiMuon keeps parameters and momentum in FP32
on GPU. The trainer disables inherited Adam offload/master-weight options;
FP32-main-gradient and stochastic-rounding modes are unsupported.

Select `optimizer=sdk.DimuonOptimizerConfig()` when constructing the managed service. Both the
`max_lora_rank` path and the eager `lora_rank` path inherit that choice when
creating models. To resume, load a checkpoint from the same optimizer family;
full-state serverless resume uses recorded optimizer identity. Managed resume
keeps the trainer choice. Legacy checkpoints without identity require explicit
selection.

The shared SFT/RL recipes still construct `AdamParams`; passing a DiMuon shape
to those recipes alone is insufficient. Use this example or an explicit loop
with both creation and step settings above.
