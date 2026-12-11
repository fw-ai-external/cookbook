# RL: customize the objective

The RL recipes default to GRPO. For built-in REINFORCE, use the
[`Config.reinforce` settings below](#trainer-side-score-centering). For a
different objective, fork the loop and edit its train step using the loss
sketches below.

## What the reference loops train

`rl_loop`, `async_rl_loop` and `async_rl_loop_serverless` default to server-side
GRPO, the trainer's `"ppo"` loss clipped to `[1 - eps_clip, 1 + eps_clip_high]`
against the rollout logprobs, with no reference model, KL or importance-sampling
correction. MoE models get completion-only router replay. This sequential
whole-window sketch shows the loss math:

```python
from training.utils.rl.algorithm import grpo as objective
from training.utils.rl.common import inference_drift_metrics
from training.utils.rl.losses import combine_prompt_groups

batch = combine_prompt_groups(prompt_groups)          # PolicyBatch; anchor = rollout logprobs
datums = objective.build_datums(batch, policy_loss)   # advantages, anchor, response mask
result = policy.forward_backward(datums, objective.LOSS_FN, loss_fn_config=objective.loss_fn_config(policy_loss))
result.metrics.update(objective.metrics(batch, result, policy_loss))
result.metrics.update(inference_drift_metrics(batch, result))
policy.optim_step(adam, grad_accumulation_normalization=objective.NORMALIZATION, emit_grad_norm_metrics=True)
```

The sync recipe builds and trains the complete batch; async recipes submit
currently ready groups together. Both keep the loss call visible for forks.
In async recipes, `track_group` records the native
future; `retain_submission` retains it even if cancellation races submission.
`submission_window` drains retained requests on failure, and `drain_groups` joins
every result before one optimizer update. `add_batch_diagnostics` computes full-window diagnostics once
after that join. A fork of `train_group` must preserve that return contract and
all-success optimizer boundary; do not optimize separately for each group.

Every util returns a flat metrics dict; merge it into `result.metrics` and the
step logger records it as `train/<name>` (see
[`step-metrics.md`](step-metrics.md#policy-objectives)).

## Objective modules

`training/utils/rl/algorithm/<name>.py`, no registry. Every module has the same
surface, so swapping objectives is one import plus its config:

| Name | What it is |
|---|---|
| `<Name>Config` | Frozen settings, validated on construction |
| `LOSS_FN`, `loss_fn_config(cfg)` | Module's trainer built-in loss (absent for the client `reinforce` module) |
| `build_datums(batch, cfg)` | Datums for that loss |
| `metrics(batch, result, cfg)` | `{PREFIX}_ratio_mean`, `{PREFIX}_clip_frac`, `{PREFIX}_kl` |
| `make_loss_fn(batch, cfg)` | Same objective as a client loss on `batch.data`, same metric names |
| `NORMALIZATION` | `grad_accumulation_normalization` for `optim_step` (GSPO: `num_sequences`) |

Modules: `grpo` (prefix `ppo`), `gspo`, `dapo`, `cispo`, `dro`, `dppo`,
`importance_sampling` (prefix `is`), `reinforce`. `igpo` is
an advantage estimator, not a loss; `sao` holds the experimental value-head
recipe's DIS loss.

```python
from training.utils.rl.algorithm import cispo as objective
policy_loss = objective.CISPOConfig(eps_low=0.2, eps_high=0.28)
# server side: the train step above, unchanged
# client side: the batch's own datums carry the loss mask
result = policy.forward_backward_custom(batch.data, objective.make_loss_fn(batch, policy_loss))
```

A new client loss is `loss_fn(data, logprobs_list) -> (scalar_loss, metrics)`;
build it on `common.run_loss_loop(batch, ...)` and name its metrics with
`common.client_loss_metrics`.

## Server TIS/MIS

All built-in RL policy losses support token TIS/MIS on compatible trainers.
Anchored losses such as PPO opt in with:

```python
loss_fn_config = {
    "anchor_logprob_source": "current_detached",
    "weighting": "mis", "weight_low": 0.2, "weight_high": 5.0,
    "target_logprob_support": "sampling_support",
}
```

Require `supports_policy_importance_sampling`, raw advantages, sampler logprobs,
and an explicit response mask. The trainer reuses its forward for a detached
anchor and weighting; no separate anchor forward is needed. Use exactly one
optimizer update per weight sync, finish publication before the next training
window, and do not reuse a batch. Rollouts can remain async. PPO's ratio is 1
with a nonzero gradient, so clipping is inactive and its gradient matches
REINFORCE with the same weights. Keep the objective's existing normalization;
MIS rejection must not shrink its denominator. Separate auxiliaries are unweighted.

The trainer reports how many tokens TIS clipped or MIS masked; steps log them as
`train/clip_*` and `train/mask_*` ([`step-metrics.md`](step-metrics.md#server-tismis-clipping)).

## Trainer-side score centering

For a score-centered run, start with extra-sampling (Monte Carlo) SC and
`weighting="none"`. Leave client-side importance weighting off as well and
pass raw advantages. SC with importance weighting remains an opt-in experiment.
Its relative performance is still being evaluated.

Use this value for `Config.reinforce` in either `rl_loop` or `async_rl_loop`.

```python
from training.utils.rl.algorithm.server_reinforce import ExtraSamplingSC, ReinforceConfig

reinforce = ReinforceConfig(score_centering=ExtraSamplingSC(num_samples=16), weighting="none")
```

Examples that expose the REINFORCE CLI accept
`--loss-fn reinforce --score-centering-estimator extra_sampling --weighting none`.
The default weight setting is `none` and the default extra draw count is 16.

Use the built-in `reinforce` loss with one sampled target per position, raw advantages,
sampling logprobs and a response mask. Bind the sampler to the same training client.
The sampler writes replay artifacts to the trainer's shared store and returns
compact references. Use temperature 1. Extra-sampling SC and `sampler_kl_coeff`
accept image datums: build `sample_extra_references` over the wire targets, where
each image reserves its `expected_tokens` positions as gaps like the prompt
(`attach_sample_extra_references` does this for multimodal rollouts), and the
trainer moves the rows to expanded coordinates, including synthesized
begin/end-of-image tokens. Deployments behind the trainer coordinator still
require text datums for score centering, and sampling replay
(`target_logprob_support="sampling_support"`) stays text-only.
The trainer must advertise built-in REINFORCE and support for the chosen
score-centering estimator. Complete-support replay also requires
`supports_target_logprob_support`. Trainer recomputed anchors score the full
vocabulary. When replay renormalizes over the captured support, skip
full-vocabulary inference drift comparisons. Capture one estimator per batch.

Both recipes preflight the selected trainer capability before rollout. Select
`TopSamplingSC(head_size=128)` explicitly for a probability-head experiment on
compatible SDK and trainer versions.
A positive `sampler_kl_coeff` requires score centering and applies to response
tokens independently of TIS/MIS weighting.

The sampler KL term estimates KL(sampler || policy). Two options control it, and
each requires a positive `sampler_kl_coeff`:

- `sampler_kl_estimator`: `"k1"` (default, `log q - log p`) or `"k3"`
  (`r - 1 - log r` with `r = p / q`; nonnegative per token, lower variance).
  - k3 is unbiased only when `E_q[p / q] = 1`. That holds when the policy is scored over the
    sampler's support, so `"k3"` requires `target_logprob_support="sampling_support"`.
  - With top-p or top-k rollouts and full-vocabulary scoring, `E_q[p / q]` is the
    policy mass on the sampled support. The gradient then also pushes that mass and can
    reverse a logit's direction. The trainer refuses that combination; use
    `"k1"` there.
- `sampler_kl_mc_draws`: average the term over the emitted token and the extra
  sampling draws. It requires extra-sampling score centering
  (`ExtraSamplingSC`).

The recipes' capability preflight does not establish support for these two
options: a trainer that predates them refuses the unknown keys when the first step is
submitted. Only the Python trainer path admits them for now. A trainer-coordinator
deployment refuses them (`reinforce v1 does not support sampler_kl_estimator`) until its
admission adds them.

- `top_sampling_kwargs(k)` records a bounded probability head for `top_sampling`.
- `extra_sampling_kwargs(k)` records stochastic draws for `extra_sampling`.
- Add `replay_mask_kwargs(top_p=...)` independently to record the complete
  sampling support for target-logprob normalization.

```python
from training.utils.rl.sampling_support import attach_sample_extra_references

datums = attach_sample_extra_references(datums, batch.sample_extra_references)
result = policy.forward_backward(datums, "reinforce", loss_fn_config={
    "score_centering": True, "score_centering_estimator": "extra_sampling",
    "weighting": "none",
})
policy.optim_step(adam, grad_accumulation_normalization="num_loss_tokens")
```

Choose stochastic decoding for extra sampling. Ordinary `top_k` and `top_p`
control generation. Replay capture additionally requests the relevant artifact.

## Recompute the anchor

Clip against a pre-update trainer snapshot instead of the rollout logprobs, for
one extra forward (`perf/old_policy_forward_time`). Everything downstream reads
`batch.anchor_logprobs`:

```python
from training.utils.rl.anchor import anchor_drift_metrics, recompute_anchor

batch, forward = recompute_anchor(policy, batch)
datums = objective.build_datums(batch, policy_loss)
...
result.metrics.update(anchor_drift_metrics(batch))   # anchor_k1, anchor_k3
```

Off-policy async (`sampling_steps_ahead > 0`) clips against the stale
sampling policy by default; recomputing gives the proximal snapshot that
decoupled PPO uses.

## Truncated importance sampling (TIS)

With a recomputed anchor, weight trained tokens by `min(pi_old / mu, cap)`
between the snapshot and the sampler. The weight scales the datum advantages,
so it works with any server-side loss:

```python
from training.utils.rl.tis import apply_tis

datums, tis = apply_tis(datums, batch, cap=2.0)   # level="sequence": one weight per response
result.metrics.update(tis)                         # tis_weight_mean, tis_clip_frac
```

With the rollout logprobs as the anchor every weight is 1. Keep advantages raw
for score centering. For an explicit REINFORCE + SC experiment with TIS, use the
trainer's `weighting="tis"` option so it can weight the extra draws and the
sampled token.

## Add reference KL

Client-side GRPO and REINFORCE add a reference penalty when the batch carries
reference logprobs. Keep reference setup outside the stock sync/async loops;
use `training.utils.rl.reference` in your custom train step. Reference scores
come from the frozen baseline, while rollout logprobs remain the clipping
anchor. They are different distributions with different purposes.

For **LoRA**, create the SDK base-only client once on the policy service:

```python
from training.utils.rl.reference import LoraReference, with_reference_logprobs

# No explicit reference shape/job: SDK shares the LoRA trainer and disables
# adapters on this client. Only forward on it; never optimize the reference.
reference = LoraReference(service.create_reference_client(policy_client=training_client))
```

For **full-parameter** tuning, provision a separate base-model inference
deployment through the SDK. Use the same validated deployment shape as the
policy rollout and enough context for the full input plus final target (and
one generated token for `compute_logprobs`). Do not bind this deployment to
policy hot-loads or publish policy checkpoints to it. No reference training
shape or second trainer is needed:

```python
from fireworks.training.sdk.deployment import DeploymentConfig
from training.utils.rl.reference import SamplerReference, with_reference_logprobs

base_sampler = service.create_inference_deployment_sampler(
    DeploymentConfig(
        deployment_id="frozen-base-reference",
        base_model=cfg.base_model,
        deployment_shape=cfg.deployment.deployment_shape,
        min_replica_count=1,
        enable_hot_load=False,
        hot_load_bucket_type=None,
    ),
    cleanup_on_close="delete",
    tokenizer=tokenizer,
)
reference_sampler = service.create_sampling_client(deployment_sampler=base_sampler)
reference = SamplerReference(reference_sampler)
```

Close the sampling client and service in `finally`/an exit stack. Service
cleanup deletes only deployments it created, leaving reattached resources to
their owner. Reference inference is separately billed. Validate model/tokenizer
identity and context coverage when choosing the reference deployment; a shorter
LoRA training shape does not constrain full-parameter inference references.
An independent reference can run in another region. To place it separately,
create and wait for a `DeploymentConfig` with an explicit region through
`DeploymentManager`, then attach it with
`service.create_deployment_sampler_for_model(deployment.name, tokenizer=tokenizer)`
and `service.create_sampling_client(deployment_sampler=base_sampler)`. The caller
owns deletion of that independently created deployment. Use a region with
available inference quota; the policy trainer's training quota is separate.

For either source, score the exact token IDs without decoding/re-encoding:

```python
batch = with_reference_logprobs(batch, reference)
policy_loss = objective.GRPOConfig(eps_clip=0.2, kl_beta=0.001)
result = policy.forward_backward_custom(batch.data, objective.make_loss_fn(batch, policy_loss))
```

The helper returns a new batch, preserves its rollout anchor, validates score
lengths/finiteness and times `reference_forward`. In an async fork, use
`batch = await asyncio.to_thread(with_reference_logprobs, batch, reference)`
under a bounded semaphore. The sampler adapter supports shifted text datums,
appends the final target token and removes the unscored first prompt position.
It requests raw base logprobs at temperature 1 without top-p/top-k truncation.
Both adapters discard policy routing replay and sampling-support metadata so
the frozen reference chooses its own experts and scores its full vocabulary.
Trainer and inference scores can differ numerically because their execution
and precision differ. Multimodal scoring needs a compatible reference trainer;
the sampler adapter cannot score image-containing inputs.

Logs `train/ref_kl` and `train/mean_kl_penalty`. The built-in loss has no
reference input, so `loss_fn_config` rejects `kl_beta > 0`. The stock RL loops
keep their fixed GRPO objective and do not provision or score references.

## Replay the sampling support (top-p)

Sample with `replay_mask_kwargs(top_p=0.95)`, convert the rollouts to a
policy batch, then attach the complete support to the trainer's built-in loss.

```python
from training.utils.rl.sampling_support import attach_sampling_mask_references, sampling_support_loss_fn_config

datums = attach_sampling_mask_references(objective.build_datums(batch, policy_loss), batch.sampling_mask_references)
result = policy.forward_backward(
    datums, objective.LOSS_FN, loss_fn_config=sampling_support_loss_fn_config(objective.loss_fn_config(policy_loss))
)
```

## Turn-level advantages (IGPO)

`rl_loop.main(cfg, rollout_fn_factory=..., prepare_batch_fn=igpo.prepare_batch(gamma=1.0))`.
Each `RolloutRun.metadata` sets `TURN_SPANS` and `ANSWER_TOKENS`; one trainer
forward scores the answer after every turn and sets `batch.token_advantages`,
which `build_datums` and every client loss read. See
`training/examples/rl/multihop_qa/`.

## Invariants

- Keep target tokens, prompt boundaries and logprob rows aligned.
- Change the anchor only through `PolicyBatch.anchor_logprobs`; never overwrite
  the rollout logprobs. Client `apply_tis` reweights advantages; built-in
  REINFORCE weighting receives raw advantages.
- Use raw inference logprobs only for drift metrics.
- Use the objective's `NORMALIZATION`
  ([`rl-gradient-accumulation.md`](rl-gradient-accumulation.md)).
- Vision datums keep Tinker's expanded coordinates: `model_input.length == N - 1`,
  image positions are zero placeholders with zero weight and advantage.
