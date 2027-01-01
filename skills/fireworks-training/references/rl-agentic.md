# RL: agentic rollout design

Use this reference when one logical rollout contains multiple policy calls,
tool calls, environment steps, retries, subagents, context rewrites, or
trainer-ready trajectories. Read [`rl-async.md`](rl-async.md) separately for
scheduler, batching, off-policy, optimizer, and publication behavior.

## Sections

- [Boundary and invariants](#boundary-and-invariants)
- [Choose an architecture](#choose-an-architecture)
- [Choose prompt construction and a token-mismatch policy](#choose-prompt-construction-and-a-token-mismatch-policy)
- [Opt-in tree lineage](#opt-in-tree-lineage)
- [Session and prompt-cache identity](#session-and-prompt-cache-identity)
- [Failure and retry policy](#failure-and-retry-policy)
- [Responsibility split](#responsibility-split)
- [Calibration checklist](#calibration-checklist)
- [Cookbook example](#cookbook-example)
- [Multi-turn task sandboxes](#multi-turn-task-sandboxes-local-docker-or-a-remote-provider)

## Boundary and invariants

Treat agentic behavior as a rollout-adapter concern, not as a different async
RL scheduler. The environment and agent may use any framework. The adapter must
turn their interaction into the standard rollout contract:

```python
async def rollout_fn(sample_prompt: dict) -> RolloutRun | None:
    ...
```

One successful call produces one logical rollout and GRPO group member. It may
return one or more trainer-ready trajectories as `RolloutSample`s in
`RolloutRun.segments`. In this reference, *trajectory* means one such trainer
input; it is not another group member. Preserve these invariants:

1. Record the exact prompt and output token IDs observed at inference. Do not
   reconstruct generated tokens from text when exact IDs are available.
2. Align every output token with its behavior log probability and, when used,
   raw log probability and Router Replay payload.
3. Set loss only on policy-generated tokens. Mask prompts, system text, user
   messages, tool results, environment observations, and repaired context.
4. Give every trajectory from the same logical run the same reward. The run
   remains one group member, receives one advantage, and broadcasts that
   advantage to all of its trajectories.
5. Make every non-append, truncation, repair, and drop decision explicit and
   observable. Never silently zip, trim, or pad malformed generated data.

Keep reward semantics separate from trace validity. A valid terminal failure
may receive reward zero when the environment defines it that way. A missing or
misaligned trace is not a task outcome and should not be converted to reward
zero merely to keep the batch full.

## Choose an architecture

The production cookbook runs one SDK-managed `TITOSidecar` inside each rollout
agent environment for message-based multi-turn RL. Alternative architectures
remain useful references, but they are not interchangeable runtime modes:

| Architecture | Use when | Main tradeoff |
|---|---|---|
| Per-environment TITO sidecar | OpenCode, Pi, Mini-SWE-Agent, or another existing harness runs inside a Docker container or remote sandbox | Preserves the rollout function and exact tokens without callbacks or another deployed service; each environment owns its loopback runtime and artifacts |
| Slime-style message tree with bounded token realignment | The harness may re-render a recent assistant response with small token drift | Preserves longer contiguous samples, but realignment is a heuristic and repaired tokens must be masked |
| Miles-style inference-side session service | High-volume multi-turn inference where strict append-only templating and prefix-cache efficiency justify a stateful service | Centralizes token accumulation and sample assembly, but adds service lifecycle, routing, template, and concurrency concerns |
| Strict append-only adapter | The harness and renderer can guarantee exact history extension | Strongest and easiest invariant; violations require retry or drop |

These are architecture choices, not `async_rl_loop` compatibility flags. Do not
add a tree or remote session service merely for prefix lookup, compaction, or a
subagent that can be trained as an independent trajectory.

### Current support boundary

Select a renderer/tokenizer pair from `training/renderer/tito/registry.py`.
Each entry pins the renderer implementation and tokenizer/template fingerprint.
The lightweight sidecar supports `glm_moe_dsa_preserve_thinking` (GLM-5.2),
`glm53_preserve_thinking` (GLM-5.3), `glm54_preserve_thinking` (GLM-5.4),
`qwen3_8` (Qwen3.8-27B), `muse_glimmer` (Muse Glimmer 30B), and `muse_spark`
(Muse Spark 1.2 open, xhigh effort; `muse_spark_<low|medium|high|xhigh>` pin
other efforts, text only). Use `full_history` for GLM-5.3, GLM-5.4, Muse
Glimmer, and Muse Spark.
Interleaved GLM history remains uncertified.
The following additional text/function-tool pairs also use `full_history`:

| Base model in `accounts/fireworks/models/` | TITO renderer | Tokenizer repository and revision |
|---|---|---|
| `deepseek-v4-flash-0731` | `deepseek_v4_flash_0731` | `deepseek-ai/DeepSeek-V4-Flash-0731@7872f01b1d1fe23eabc4c98b48bffcef5a386062` |
| `deepseek-v4-pro-0813` | `deepseek_v4_pro_0813` | `deepseek-ai/DeepSeek-V4-Pro-0813@72e1d3230f6c080a530b0a1d46f8eb4602340597` |
| `deepseek-v4p1-flash` | `deepseek_v41_flash` | `deepseek-ai/DeepSeek-V4.1-Flash@2cba9e42aa026125f3ed06c6d98c1db82f7ca027` |
| `glm-5p3-flash` | `glm53_flash_preserve_thinking` | `zai-org/GLM-5.3-Flash@690b705278a3a58e538fcb37c2ca8b5f9511213c` |
| `glm-5p4` | `glm54_preserve_thinking` (and `_low`, `_high`, `_max`) | `zai-org/GLM-5.4@e123c583d8cea643b7fec941d9b4b925a4ca4c2b` |
| `qwen4-35b-a3b` | `qwen4`, `qwen4_vl` (high), `qwen4_vl_disable_thinking` (off) | `Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8` |
| `kimi-k3p1-pro` | `kimi_k31` | `moonshotai/Kimi-K3.1-Pro@d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` |
| `kimi-k3p2-flash` | `kimi_k32_flash` (and `_low`, `_medium`, `_high`, `_xhigh`, `_max`) | `moonshotai/Kimi-K3.2-Flash` (unpinned; pass local `--source <checkpoint-dir>` until published) |

For Qwen4, [build the fast tokenizer](../../../training/renderer/README.md#qwen4-text-rl)
with `python -m training.tokenization.qwen4 ./qwen4-fast` and pass
`--tokenizer-model ./qwen4-fast` to the TITO recipe. The sidecar accepts
text and function tools only. Use the
[regular multimodal renderer](renderer.md) for images.

Use the matching renderer for the exact model. These DeepSeek, GLM,
and Kimi pairs support text and function tools. Check tool calls, tool results,
multi-turn history, and token alignment on your deployment before training.
The [renderer verification guide](renderer-verification.md) covers these
checks. For Qwen3.6-35B-A3B, validate `qwen3_6_preserved` in `full_history`
mode on your deployment before training. For Kimi K3.1 Pro and Kimi K3.2 Flash,
build the compatible tokenizer with
`python -m training.tokenization.kimi_k31 <out-dir>` or
`python -m training.tokenization.kimi_k32_flash <out-dir> [--source <checkpoint-dir>]`
and pass that directory as `--tokenizer-model`.

### Host-side runtime for isolated Docker agents

An SDK host process can own the sampler, tokenizer, and sidecar while an agent
container contains only its existing runtime. Set `bind_address` to that Docker
network's bridge gateway IP, obtained from `docker network inspect`; the SDK
advertises the same address in the trajectory endpoint. For example:

```python
from fireworks.training.sdk import TITOSidecar

sidecar = TITOSidecar.from_deployment_sampler(
    setup.sampler,
    renderer=renderer,
    max_context_tokens=131072,
    max_output_tokens=4096,
    bind_address=bridge_gateway_ip,
)
await sidecar.start()
endpoint = sidecar.create_trajectory()
```

Configure the harness with `base_url=endpoint.openai_base_url` and `api_key=endpoint.api_key` for that trajectory.
Keep Docker network access scoped to the agent container. Standard Harbor
adapters work with local Docker and supported remote sandbox providers.

TITO preserves tool arguments and validates token alignment across turns.
Use the configured drift policy when the harness or renderer rewrites history.

### Slime reference

[Slime's coding-agent example](https://github.com/THUDM/slime/tree/main/examples/coding_agent_rl)
records turns in a per-session message tree. Its trajectory builder can realign
a bounded drift inside the most recent response by replacing that tail with the
later prompt representation and masking the replacement; earlier or larger
divergence forks. This retains continuity for expected re-rendering drift, but
the realignment rule must be validated against the selected renderer and model.

Do not copy a threshold without replaying real traces. Record how often the
rule realigns, forks, or rejects, and inspect representative cases.

### Miles Session v2 reference

[Miles' Session v2](https://github.com/radixark/miles/tree/main/miles/rollout/session/v2)
is a separate service between an OpenAI-message agent and the inference router.
It owns append-only message validation, pretokenized token accumulation,
limited retry rollback, and server-side sample assembly. The agent sends
messages while the service reuses accumulated input IDs, which avoids
client-side re-tokenization and can preserve inference prefix caching. Miles
requires a verified TITO chat template and rejects unsupported history edits.

Fireworks' incremental strategy renders appended messages under a synthetic
anchor and joins the suffix to an exact sampled checkpoint. The tree lineage
policy matches committed parents within each environment-local sidecar. Miles
also supports configurable leaf selection and finalizes shared completion
ownership after that selection.

Choose this pattern for measured throughput or trace-movement benefits, not
only to make the rollout adapter look smaller. Plan service affinity, cleanup,
hotload behavior, concurrency, failure recovery, and version compatibility.

## Choose prompt construction and a token-mismatch policy

`full_history` is the default. It renders every incoming request's complete
messages and tools, uses those IDs for inference, and compares them with the
exact tokens already retained in the active segment. The comparison selects a
training-materialization disposition; it never changes or repeats inference.

Experimental `incremental` mode runs before inference. It preserves the
previous exact checkpoint,
renders appended messages under a synthetic structural anchor, and applies a
renderer-declared token-junction rule. It deliberately does not require equality with a
full replay, because that would erase the historical replay drift it is meant
to avoid. Unsupported joins split onto a full-rendered prompt or reject under
strict policy. `realign` is therefore a full-history disposition; successful
incremental continuation is an exact `append`.

### Split

Close the valid exact segment and fully render the actual incoming request as a
new segment. Return both under the same `RolloutRun`, preserving sampled
outputs, reward, group membership, and advantage. This is the production
`TITOSidecar` default for compaction, semantic history rewrites, length-closed
turns, render-contract changes, and every mismatch ineligible for bounded
realignment.

Splitting is lossless and easy to audit. It increases trainer trajectory
count, and a new segment cannot reuse a prior generated suffix as trainable
ancestry.

### Realign

Realignment is an optional best-effort packing optimization inspired by Slime's
coding-agent materializer. It is eligible only when semantic history is
unchanged and the first mismatch lies inside the most recent assistant response.
Compute the exact coverage that would be reconstructed:

```text
masked_tokens = len(current_full_prompt) - start_of_previous_assistant_response
```

When `masked_tokens < max_masked_tokens`, replace from the start of that
assistant response with the corresponding exact full-prompt tail and mask the
complete replacement. Earlier exact actions remain trainable. Equality or a
larger span splits, and `max_masked_tokens=0` disables realignment. The bound is
on training coverage discarded, not on the length of the newly sampled action.
Never search for a plausible token alignment or reconstruct sampled output from
text.

### Reject or retry

If exact append-only behavior is part of the protocol, raise a trace-integrity
failure and retry the logical rollout. Drop it after the configured retry
budget. Use this for mismatched output IDs, log probabilities, or routing
payloads that cannot be repaired without fabricating training data.

### Prevent mismatch in a session service

Let an inference-side service own the accumulated input IDs and admit only
supported message appends or rollback. This moves enforcement closer to
tokenization and caching, but it is an alternative centralized architecture,
not a mode of the per-environment sidecar. It does not remove the need to
validate the final trainer payload.

## Tree lineage

TITO uses tree lineage for all rollouts. Remove `--tito-lineage-mode` from
existing Harbor commands.

Tree lineage can resume each branch from its previous checkpoint. Prompt
rewrites that change sampled tokens can create a new segment.

Tree lineage can improve training efficiency by reducing repeated prompt
tokens and the number of trainable segments when exact branch continuations
interleave. It retains valid sibling continuations and uses each shared
completion as a loss target at most once. Straight-line trajectories already
avoid that repetition. The verifier reward is trajectory-scoped. A subagent
that can be scored independently gets its own trajectory and reward. A retry
starts a fresh trajectory and affinity key.

Segment boundaries define sequence-level weighting. Merging a continued
branch can change GSPO, sequence-level importance weighting, and
sequence-normalized metrics. Validate those weights when resuming a run that
previously used linear lineage.

TITO requires a Training SDK with the native TITO extension. Follow
the [SDK setup guide](sdk-setup.md) on the training host and in the sandbox.

`full_history` is the default prompt mode and renders the complete request before checking token alignment. `incremental`
is an opt-in renderer mode that can append a suffix to the checkpoint when
supported. An aligned turn can have an `append` disposition in either mode.
Set the renderer mode with `--tito-prompt-mode`.

The supported Linux wheel already contains the Rust extension. Installing
it and copying it into the sandbox require no Rust toolchain. For an
editable SDK checkout, build the extension before creating the Harbor
bundle. The controller and sandbox must both be able to load the same
binary, since the bundle copies the installed SDK files.

Tree artifacts use schema v2. Use the original SDK release to read a saved
linear v1 artifact. Recapture the rollout with a sampler bound to the trainer's
shared store to produce a current training artifact.

Do not call every non-append history "compaction." Dynamic system fields,
subagent roots, retries, tool rewrites, renderer changes, and genuine context
compaction can all produce different histories. Record the observed boundary
kind; infer a cause only when the harness exposes it.

## Session and prompt-cache identity

Keep these identities separate:

| Identity | Purpose |
|---|---|
| Logical rollout ID | Reward, artifacts, metrics, and GRPO membership |
| Environment trial ID | Sandbox/container lifecycle and verifier result |
| TITO trajectory ID | Selects one independent trajectory engine inside the environment sidecar |
| Serving-affinity key | Routes model turns from one attempt to a compatible rollout replica |
| Retry attempt ID | Prevents failed trace state and cache affinity from leaking into a new attempt |

Each rollout attempt binds a stable typed `prompt_cache_key` for all policy and
auxiliary model calls. Keep this key separate from the TITO trajectory ID. A cache hit is an optimization
and never proves token lineage. Compaction keeps the rollout affinity key even
though the new segment's first request establishes a different prefix on that
replica. Create a fresh trajectory and affinity key for a retry.

If throughput requires stronger cache semantics, measure and adopt an explicit
session service. Document who owns session creation, routing, rollback,
collection, deletion, sampler-version changes, and abandoned-request cleanup.

## Failure and retry policy

Let admitted trajectories finish and score eligible results under the run's
reward and version rules. Adjust admission to limit new work under load.
Avoid intentionally cancelling in-flight requests or dropping otherwise
valid trajectories to improve scheduling. Explicit request-ID cancellation
is outside the Cookbook rollout policy. Faults and shutdown still use the
normal cleanup path.

Classify failures at the rollout boundary:

| Failure | Default disposition |
|---|---|
| Valid verifier or terminal environment outcome | Return the environment reward, including zero when defined |
| Transient environment, container, or transport failure | Retry the complete logical rollout within a bounded budget |
| Token, log-probability, routing, or unparseable trace-integrity failure | Retry from a clean attempt; drop after exhaustion |
| Unexpected ordinary adapter exception | Log the traceback and discard at the adapter's documented trajectory boundary, or propagate if the adapter does not own that boundary |
| Control-plane cancellation | Propagate; do not convert it to a trajectory drop |

Start retries in a fresh environment with a fresh trajectory. Return `None` after exhausted
retries to keep malformed data out of group assembly. Supporting an explicit
terminal-failure reward is useful, but keep it an opt-in algorithm choice.

`async_rl_loop` bounds incomplete-group retries and then advances the dataset.
If every row is rejected, it can finish with zero optimizer steps. Treat the
returned step plus `producer/trajectory_drops_total` and
`producer/rows_rejected_total` as an experiment success check.

### Malformed tool calls

The agent receives the usual tool parse error and the SDK records a
`TITOMalformedToolCall` in `artifact.malformed_tool_call` when it can retain the
exact rejected policy turn. The status contains a `reason_code` and a
`turn_id`. The SDK leaves scoring to the caller.

The Cookbook TITO materializer assigns reward `0.0` to a verified malformed
tool action and includes its sampled tokens in the training loss mask. This
covers missing or unknown tool names, invalid argument JSON, arguments that
decode to a non-object at a normal stop with complete finite sampling
logprobs. An invalid JSON literal in a typed argument
(`tool_invalid_argument`) also qualifies when the renderer confirms the
tools block closed and the sampler reported a normal finish with one
finite logprob for each completion token. This requires the updated SDK. With the older supported SDK
minimum, typed rejections keep the existing parser-failure behavior. Ambiguous parser errors, structurally
open tool blocks, length truncations, missing logprobs, and sampler failures
follow the existing failure policy.

When a Harbor caller sets `trials_dir`, a trial that streams its compact TITO
artifact before sandbox teardown also publishes the verified artifact,
manifest, and `COMPLETE` marker under `artifacts/tito/compact/` with
owner-only file permissions. Trials in a
temporary directory publish nothing. A local disk problem during this
diagnostics-only publication is logged and does not change the rollout.

## Responsibility split

TITO records model turns and checks token alignment. The harness manages
the agent, tools, and sandbox. The verifier provides a reward for each
completed trial. The Cookbook uses those outputs to build training samples.

## Calibration checklist

Before a paid training run:

1. Run sampling-only calibration on at least five representative tasks when
   the dataset permits it.
2. Inspect high-reward, low-reward, long, multi-turn, tool-heavy, retried, and
   non-append traces.
3. Reconstruct every recorded complete prompt and replay every observed
   clean/realign/new-segment decision through the certified renderer contract.
4. Assert token/logprob/loss-mask lengths and optional R3 alignment at the
   rollout gate.
5. Confirm multiple returned segments remain one logical rollout in reward,
   advantage, grouping, and rollout metrics.
6. Measure append, realign/masked-token, new-segment/reject, retry, drop,
   zero-turn, and rollout-length distributions.
7. Confirm a broken trace is dropped, while a legitimate terminal environment
   result receives the configured reward.
8. Start with a short checkpointed training gate and inspect trajectories again
   before scaling the dataset.

## Cookbook example

`training/examples/harbor_rl/harnesses/opencode/`, `pi/`, `mini_swe/`, and
`mimoagent/` are concrete adapters over the same sidecar contract. Each
describes itself once as a `HarborHarness` (agent import path, pinned version,
call classifier, materializer); the harness-neutral
`harbor_rl/tito/rollout.py` `HarborRollout` owns its typed `HarborSettings`
(sidecar settings in `TITOSidecarSettings`), fresh-trajectory
retries, trial admission, and artifact processing.

Select the harness with `get_rollout_builder(name)` and install the matching
task dependencies with `get_task_preparer(name)` from
`training.examples.harbor_rl.harnesses`. Pass the renderer name and prompt
mode explicitly in `TITOSidecarSettings`. Check the startup log for the
selected harness, renderer, tokenizer, prompt mode, and bundle digest.
For Qwen3.8-27B, the Harbor examples default to the certified tokenizer
revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. An explicit revision takes precedence and
still needs to match the renderer's tokenizer contract.

Every harness runs the same trial for training and evaluation. By default both
return a validated TITO trajectory. Fixed held-out evaluation can opt into
`reward_only=True` to keep official verifier scores even when a trajectory
cannot be used for training. Reward-only evaluation omits trainable-token metrics.
An absent verifier score stays ungraded.

- Harbor owns local Docker task execution and verifier reward;
- OpenCode, Pi, Mini-SWE-Agent, or mimoagent supplies the multi-turn agent and tool behavior;
- one environment-local `TITOSidecar` records exact sampler responses and may
  route multiple independent trajectories;
- the shared renderer layer resolves structured model messages and parses tools;
- harness-local code owns call classification, compaction reconciliation, and
  agent lifecycle; the shared rollout owns attempt retries;
- full-history mode renders every request before inference, while experimental
  incremental mode joins the stored checkpoint to a model-owned suffix; any
  incompatible boundary closes the segment and uses a full-rendered current
  prompt as the next masked segment within the same logical run.

For R3, the Harbor adapters follow the recipe's sampling kwargs. MoE runs
request completion-only routes by default; a fork that sets `echo=True`
alongside `include_routing_matrix=True` also captures the initial prompt and
newly added user/tool context. The sidecar captures those routes
incrementally, and the materializer preserves their token alignment.
Prompt/tool tokens remain loss-masked; prompt construction stays in the
selected renderer mode.

The task entry points in `harbor_rl/` (`train_opencode.py`, `train_pi.py`,
`tasks/{dabstep,terminal_bench,textworld}/train.py`) are each task rows + a harness `make_rollout_fn` + a recipe
`Config` + `main`, with the harness factory bound to its settings by
`functools.partial`; their shared CLI, `harbor_settings(...)`, and sampling-only
scoring live in `harbor_rl/common.py`.
Preparation is also composed by the runner: dataset inspectors such as
`tasks.deep_swe.dataset.inspect_deep_swe` provide source provenance, while
`harbor_rl.preparation.prepare_harbor_tasks` accepts the selected installer
callable and records harness identity plus source/prepared hashes. Bind agent
version and image options at the runner with `functools.partial`; datasets do
not enumerate harnesses or select versions.
The default qualification and training path is **Pi + DeepSWE + one
environment-local TITO sidecar in `full_history` mode**. OpenCode and
Mini-SWE-Agent are alternate adapters over the same harness-neutral contract;
they are not dependencies of the default path. The shipped Pi command disables
unrelated extensions and rejects `/tree` and `/fork`; Pi subagent/child support
is not claimed. Supporting it requires the owning adapter to launch each child
with its own TITO trajectory. Fork only the adapter
pieces that match the target harness. Harbor is environment support, neither
agent is required by `async_rl_loop`, and all retain the ordinary
`rollout_fn(sample_prompt) -> RolloutRun | None` boundary.

## Multi-turn task sandboxes: local Docker or a remote provider

Harbor trials select the task sandbox through `HarborSettings.environment`.
Use `"docker"` for local containers and `"e2b"` for remote sandboxes.
Install Harbor 0.21.0 with the E2B 2.62.0 SDK for remote runs. The OpenCode
example prepares templates before sampling when using `--harbor-environment e2b`.

The environments share a rollout contract. Placement, CPU capacity, network
overhead, and provider limits can change end-to-end performance.

### Remote sandbox performance preflight

**Treat remote sandbox performance as a separate scaling concern.** Sandbox
setup, tools, verification, and data movement can dominate RL wall time and
cause severe throughput regressions while model serving remains fast. Async
overlap does not remove a sustained shortage of completed, valid rollouts.
When recommending Harbor with a remote provider, include this caveat and a
measurement plan before increasing training or rollout capacity.

The cookbook runs a client-side orchestrator and delegates sandbox execution
to the chosen provider. This integration alone does not provide durable,
Fireworks-hosted orchestration or guarantee sandbox colocation. Plan driver
supervision, checkpoints, and restart recovery separately. Check provider
placement, network latency, transferred bytes, and applicable transfer charges
across the client, sandbox fleet, and Fireworks endpoints.

Before scaling a remote run:

1. Compare the same representative short, long, tool-heavy, and verifier-heavy
   tasks with Docker and the remote provider, holding the model, harness,
   token budget, task images, and reward contract fixed. Record CPU/memory
   differences. Measure cold setup separately from warm-template execution.
2. Test low concurrency and the intended rollout concurrency. Record completed,
   valid rollouts per second, per-trial median and p95 wall time, verifier
   tails, timeouts, retries, and drops. One successful trial does not establish
   fleet throughput; raising concurrency can worsen CPU contention and provider
   queueing.
3. Break down `tito/trial/environment_setup_seconds`, `agent_setup_seconds`,
   `agent_execution_seconds`, `verifier_seconds`, and `trial_wall_seconds`
   (each under `tito/trial/`, with `_mean` and `_max` summaries). Agent execution
   includes model calls and tool work; it is not pure inference time. Use
   per-trial artifacts for percentiles and inspect failures too. Missing
   timing data does not mean a phase was free.
4. Inspect provider calls, artifact upload/download, and gaps between phases
   alongside inference timing. Compare valid-rollout supply with training
   demand using the [async RL timing metrics](async-rl-metrics.md#read-the-timing-boundary).
   `perf/wait_time_ratio` measures client-loop wait, not physical GPU idleness.
5. Set a workload-specific throughput and tail-latency acceptance target.
   Recheck it after changing the provider, CPU allocation, images, harness, or
   concurrency. Resolve the measured bottleneck before expanding the run.

### Sandbox lifecycle

Each trial uses one environment for the agent's full multi-turn attempt. A
retry starts a fresh attempt. Measure setup, agent execution, verification and
artifact collection separately on your own workload.

### Verification performance

The default `verifier_environment_mode` uses a separate environment for grading.
Measure verifier time and tail latency under your intended concurrency.

If the verifier is your bottleneck, compare these options with measurements:

- **Bound concurrency.** `HarborSettings.max_concurrent_trials` limits whole
  trials. Separate verifier admission requires a Harbor/task integration
  change; it is not a shipped independent cookbook concurrency setting.
  Test whether a smaller cap reduces contention enough to improve throughput.
- **Right-size verifier CPU and memory.** Check task resource requests and
  actual utilization before increasing the provider tier. More concurrent
  trials do not compensate for a CPU-starved verifier.
- **Consider separate local verification** only through a task integration
  that preserves the pinned tests, dependencies, candidate patch, isolation,
  and reward semantics. Keep untrusted task code in an isolated environment;
  never run it directly on the training host. Verification remains required
  before its rollout can supply a graded training sample.
- **Reuse the agent sandbox only when grading permits it.** Fresh verifier
  isolation may be part of the reward contract. Reuse must not let agent
  state or modified tests change the grade, and needs task-level validation.

Watch `tito/trial/verifier_seconds_max` next to its `_mean`: a large gap
indicates a tail worth investigating. Check task mix, resource contention,
provider scheduling, and failures before attributing the cause.

### Choosing

Iterate locally — no provider latency, no template builds, full host CPU, and
a debugger on the same machine — then scale out remotely for isolation and
parallelism beyond one host. Prebuild remote templates in waves before
rollouts fan out (`prebuild_e2b_templates`) so trials start from ready
templates instead of building inline, and consider isolated local verification
when the task allows it.

Harbor uses an isolated sidecar for Docker and E2B. The trusted sidecar owns
the inference credential. Agents use a trajectory-scoped endpoint on their
private task network. For E2B, build task images separately, load them on
the runner, and set `[environment].docker_image` in `task.toml` before calling
`prebuild_e2b_templates`. Use the same prebuilt workflow for third-party
tasks and network-dependent builds on local Docker. Prepare templates before
rollout. Its manifest can be passed to
`HarborSettings.e2b_template_manifest`. A separate verifier runs in its own
offline sandbox, from a provider-built template with a digest-pinned base
in `tests/Dockerfile`. Keep prepared tasks immutable during rollout.
Provider and template validation run before agent startup.
