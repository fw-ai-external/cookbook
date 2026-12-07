# Deploy your fine-tuned model + troubleshooting

*Source of truth: [Specialized Model Inference](https://docs.fireworks.ai/serverless/specialized-model-inference/overview.md) · [Deploying fine-tuned models](https://docs.fireworks.ai/fine-tuning/deploying-loras.md) · [numerics alignment](https://docs.fireworks.ai/fine-tuning/rl-rollout-integration.md) — defer to the live docs for current behavior.*

Take a trained adapter live, smoke-test it, tear it down to stop spend, keep numerics aligned, and recover from common failures.

## Choose how to serve the trained model

After a run that promoted a model, offer the user both options. Recommend
Specialized Model Inference (SMI) when SMI supports the adapter: the base model
is in the SMI
[supported models table](https://docs.fireworks.ai/serverless/specialized-model-inference/overview.md),
the LoRA rank is within its limit, and the model is not encrypted with a
customer-managed key (CMEK). Otherwise recommend an on-demand deployment.

| Option | Use when | Cost |
|---|---|---|
| **SMI**: the LoRA on the shared serverless pool (access: see the SMI page) | The base model is on the SMI list; trying the model, or spiky traffic | Per token at the base model's serverless price; no charge to load it or keep it loaded |
| **On-demand deployment**: live merge or multi-LoRA | Any other base model; steady heavy traffic; consistent latency, isolated GPUs, or higher-precision serving | Per GPU-hour while replicas run, even with no traffic |

Loading onto SMI and creating a deployment both change the account. Get
separate approval for the option the user picks.

## Serve on SMI (serverless, per token)

Read the [SMI page](https://docs.fireworks.ai/serverless/specialized-model-inference/overview.md) first for the current models, rank limit, adapter
slots per account, and access. Load the promoted model:

```python
model = f"accounts/{account}/models/<FINE_TUNED_MODEL_ID>"
dm = client.lora.load(model=model, serverless=True)
deployed_model_id = dm.name.rsplit("/", 1)[-1]  # keep it: unloading needs it
```

The SDK docstring for `serverless` predates SMI. This call sends the same
request as the REST example on the SMI page.

- Loading takes under 5 minutes. Then call `model` like any serverless model,
  with no `#` suffix.
- The first request downloads the adapter and can take up to a minute. Set the
  client timeout to 300 s. A `404` in the first minutes usually means it is
  still loading: retry the same request once a minute for up to 5 minutes before
  troubleshooting.
- The copy can stay `DEPLOYING` until the first request, which completes the
  load.
- Load errors share status codes, so read the message:
  - "serverless LoRA is not enabled for this account on base model ...": the
    account has no SMI access for that base model (it may have access on
    others). Tell the user to ask their account team or support@fireworks.ai,
    and offer an on-demand deployment instead.
  - "account has reached its serverless LoRA adapter quota": the account's SMI
    slots for that base model are full. From `client.lora.list()`, show only
    copies with `serverless=True` whose adapter is on that base model, and let
    the user pick one to unload (see the unload rule below). Never offer a copy
    on a dedicated deployment: unloading it stops that deployment serving the
    adapter and frees no SMI slot.
  - "serverless LoRA capacity for base model ... is full": the shared pool for
    that base model is full, not the account's slots. Unloading an SMI copy on
    that base model the account no longer uses can free a place (see the
    unload rule below). Otherwise offer to try again later, or an on-demand
    deployment.
  - "maximum number of deployed models": the account-wide limit on loaded
    models, counting dedicated copies too. Tell the user; they can unload a copy
    they no longer use or ask support for a higher limit.
  - Rank above the limit, a CMEK-encrypted model, or a base model SMI doesn't
    support: SMI can't serve this adapter. Offer an on-demand deployment.
- Unload with `client.lora.unload(deployed_model_id)`, only for a copy this
  session loaded and only after the user approves. For a copy that was already
  loaded, give the user the command to run themselves:
  `firectl model unload-lora <FINE_TUNED_MODEL_ID> --serverless --wait -a <ACCOUNT_ID>`,
  with the account the SDK client uses. A
  loaded adapter costs nothing while idle, so unload only to free a slot or
  when the user asks.
- To show SMI before any training, call the public adapter
  `accounts/fireworks/models/glm5p3-flash-us-caveman-lora`. Any account can
  call it without loading it.

## Serve on an on-demand deployment

Use this when SMI doesn't support the base model, or the user picks it. Two
methods:

| | **Live merge** | **Multi-LoRA** |
|---|---|---|
| How | LoRA merged into base at deploy → one model | Base + addons; adapters loaded per request |
| # LoRAs | One per deployment | Many per deployment |
| Perf | Matches base | Slightly higher TTFT; lower max throughput |
| Best for | Single model in prod | Experiments / many variants |

The agent creates, checks, and deletes deployments through the Python SDK.
`firectl` blocks agent mutations; the `firectl` blocks below are for the user to
run themselves. A deployment is a paid resource: get separate approval first.

**One adapter → live merge** (simplest). Always set a deployment shape. Find a
deployable one, or pass `"default"` to let the server pick a validated one:

```python
import time

# client = Fireworks(account_id=account), resolved as in getting-started.md
model = f"accounts/{account}/models/<FINE_TUNED_MODEL_ID>"
shapes = client.deployment_shape_versions.match_for_model(model)
print([v.name for v in shapes.deployment_shape_versions or []])  # .../deploymentShapes/<SHAPE>/versions/<v>

dep = client.deployments.create(
    base_model=model,
    deployment_id="<DEPLOYMENT_ID>",
    deployment_shape="accounts/fireworks/deploymentShapes/<SHAPE>",  # or "default"
    min_replica_count=0, max_replica_count=1,
)
deadline = time.monotonic() + 60 * 60   # the SDK does not wait; bound it like firectl --wait
while (d := client.deployments.get("<DEPLOYMENT_ID>")).state != "READY":
    if d.state in ("FAILED", "DELETING", "DELETED") or time.monotonic() > deadline:
        raise SystemExit(f"Deployment {d.name} is {d.state}: {d.status}. Diagnose it, "
                         "then delete it with approval so it stops billing.")
    time.sleep(30)
```

**Multi-LoRA** needs a **BF16** shape (FP8/FP4 reject addons):

```python
shapes = client.deployment_shape_versions.match_for_model(
    "accounts/fireworks/models/<BASE_MODEL_ID>", enable_addons=True)
client.deployments.create(
    base_model="accounts/fireworks/models/<BASE_MODEL_ID>",
    deployment_id="<DEPLOYMENT_ID>",
    deployment_shape="accounts/fireworks/deploymentShapes/<SHAPE>",
    enable_addons=True,
)
# after it is READY:
client.lora.load(model=f"accounts/{account}/models/<FINE_TUNED_MODEL_ID>",
                 deployment=f"accounts/{account}/deployments/<DEPLOYMENT_ID>")
# route per request: model="<model_name>#<deployment_name>"
```

**For a user who runs commands themselves (`firectl`).** A bare `firectl deployment create <model>` opens an
interactive shape picker (choosing "Create without using shape" fails with
`accelerator_type must be specified for non-embeddings engines`), so pass the
shape and `--wait`:

```bash
firectl deployment-shape-version match --model "accounts/<ACCOUNT_ID>/models/<FINE_TUNED_MODEL_ID>"
firectl deployment create "accounts/<ACCOUNT_ID>/models/<FINE_TUNED_MODEL_ID>" \
  --deployment-id <DEPLOYMENT_ID> \
  --deployment-shape accounts/fireworks/deploymentShapes/<SHAPE> --wait
# Multi-LoRA:
firectl deployment-shape-version match --model accounts/fireworks/models/<BASE_MODEL_ID> --enable-addons
firectl deployment create "accounts/fireworks/models/<BASE_MODEL_ID>" \
  --deployment-shape accounts/fireworks/deploymentShapes/<SHAPE> --enable-addons --wait
firectl load-lora <FINE_TUNED_MODEL_ID> --deployment <DEPLOYMENT_ID>
```
> **Addon gotcha:** addons work only on **BF16** shapes (FP8/FP4 reject addons). Use a BF16 shape or live merge.

Docs: [Deploying fine-tuned models](https://docs.fireworks.ai/fine-tuning/deploying-loras), [On-demand deployments](https://docs.fireworks.ai/guides/ondemand-deployments).

## Preemptible deployment (optional eval / batch feature)

Preemptible is a `firectl` flag the SDK `deployments.create` does not expose, so
it is a **user-run** step: give the user the command below. Use it only
when the installed CLI exposes `--preemptible` in `firectl deployment create --help`. It borrows idle capacity and can be reclaimed at any time. Otherwise the agent creates a bounded on-demand deployment through the SDK and tears it down immediately after evaluation.

> **Eval / batch only.** It can disappear mid-request — never point production or latency-sensitive traffic at it.

Feature probe:

```bash
firectl deployment create --help | grep -q -- '--preemptible'
```

Do not use the flag when this probe fails.

```bash
firectl deployment create accounts/fireworks/models/<MODEL> \
  -a <ACCOUNT_ID> \
  --deployment-id <NAME> --display-name <NAME> \
  --deployment-shape accounts/fireworks/deploymentShapes/<SHAPE> \
  --min-replica-count 1 --max-replica-count 1 \
  --preemptible --wait
# e.g. <MODEL>=glm-5p2, <SHAPE>=glm-5p2-minimal
# --wait blocks until ready (1h default; tune with --wait-timeout)
```

- **`--preemptible` is immutable** — set at create, can't be toggled on/off later. To change it, delete + recreate.
- Check status: `client.deployments.get("<NAME>")` (or `firectl get deployment <NAME> -a <ACCOUNT_ID>`), then send eval requests like any model endpoint.
- **Tear down when done** to release the borrowed capacity: `client.deployments.delete("<NAME>")` (or `firectl delete deployment <NAME> -a <ACCOUNT_ID>`).

## Smoke-test (a READY state is not serving proof)

`State: READY` does not prove the model serves. Send a **real request and confirm HTTP 200** before reporting success or running an eval. Right after `deployment create`, early routing errors are usually transient within the readiness window, so poll with a short backoff rather than failing on the first error.

Addressing the inference `model` depends on where the adapter is loaded:
- **SMI:** the plain model ID, `accounts/<account>/models/<FINE_TUNED_MODEL_ID>`.
- **Live-merge deployment:** the bare model id returns `NOT_FOUND` on a fresh deployment, and so does `model="<model>#<short-deployment-name>"`. Use the **full** reference `model="<full-model-path>#<full-deployment-resource-path>"` — e.g. `accounts/acme/models/my-tune#accounts/acme/deployments/my-tune-dep`.
- **Multi-LoRA:** route `model="<model_name>#<deployment_name>"`.

Send the request to `POST https://api.fireworks.ai/inference/v1/chat/completions`. A base-only response usually means the adapter wasn't promoted/loaded; a `NOT_FOUND` usually means wrong addressing for the serving path above.

> **Reasoning base models (e.g. Qwen3):** the model emits `<think>…</think>` before the answer. Budget enough `max_tokens` for the thinking span — a small value like 16 truncates before the answer (`finish_reason=length`) and makes serving look broken — or disable reasoning, and parse the label **after** `</think>`.

### Give the user a way to try it

After the request returns HTTP 200, give the user two ways to try the model
themselves, with the real IDs filled in. Do this only for a model that stays
served: SMI, or an on-demand deployment the user keeps. Skip it for a
deployment the plan deletes, since neither way works once it is gone.

- **Playground link** (SMI or a live-merge deployment):
  `https://app.fireworks.ai/playground?model=<NAME>`. On SMI, `<NAME>` is the
  model, `accounts/<account>/models/<FINE_TUNED_MODEL_ID>`. On a live-merge
  deployment, it is the deployment,
  `accounts/<account>/deployments/<DEPLOYMENT_ID>`. On a multi-LoRA
  deployment, give only the curl command: the link names the deployment, not
  the adapter.
- **A curl command to run in their own terminal.** Fill in:
  - `<PROJECT_DIR>` in the key-loading block from [SDK setup](sdk-setup.md)
    step 3, which goes first, so the key comes from `.env` and is never
    printed.
  - `<MODEL>` as in the list above for the serving path.
  - `<MAX_TOKENS>`: at least what the smoke-test request needed to finish
    (`finish_reason` `stop`), and 1024 or more for a reasoning model.
  - `<PROMPT>`: a prompt like the training data, pasted as is on the line
    before `FIREWORKS_PROMPT_END`. The shell passes it to Python as plain text
    and Python builds the JSON, so quotes or shell syntax in it cannot break
    the command or run anything. If the prompt contains a line
    `FIREWORKS_PROMPT_END`, pick another prompt. If it contains a line of
    three or more backticks, show the command in a fence with more backticks
    than that line, so the chat shows it as one block.
  - `<IMAGE_PATH>`: if the training rows include an image, the path to a
    similar image file (no quotes in the path); otherwise leave it empty.

```bash
# key-loading block from sdk-setup.md step 3 goes here
export FW_MODEL='<MODEL>' FW_MAX_TOKENS='<MAX_TOKENS>' FW_IMAGE='<IMAGE_PATH>'
python3 -c '
import base64, json, mimetypes, os, sys

content = sys.stdin.read().rstrip("\n")
if os.environ["FW_IMAGE"]:
    path = os.environ["FW_IMAGE"]
    kind = mimetypes.guess_type(path)[0] or "image/jpeg"
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    content = [
        {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{data}"}},
        {"type": "text", "text": content},
    ]
print(json.dumps({
    "model": os.environ["FW_MODEL"],
    "max_tokens": int(os.environ["FW_MAX_TOKENS"]),
    "messages": [{"role": "user", "content": content}],
}))
' <<'FIREWORKS_PROMPT_END' | curl -sS --max-time 300 https://api.fireworks.ai/inference/v1/chat/completions \
  -H "Authorization: Bearer $FIREWORKS_API_KEY" \
  -H "Content-Type: application/json" \
  --data-binary @-
<PROMPT>
FIREWORKS_PROMPT_END
```

## CLEAN UP — stop the spend

On-demand bills by **GPU-second while replicas are active, even with no traffic**:
```python
import fireworks

try:
    client.deployments.delete("<DEPLOYMENT_ID>")
except fireworks.APIStatusError as exc:
    # Deployments that served traffic in the last hour fail with FailedPrecondition
    # ("pass --ignore-checks"). Force only after the user approves:
    if "ignore" not in str(exc).lower():
        raise
    client.deployments.delete("<DEPLOYMENT_ID>", ignore_checks=True)
try:
    state = client.deployments.get("<DEPLOYMENT_ID>").state
except fireworks.NotFoundError:
    state = "DELETED"
print(state)  # DELETING or DELETED means teardown went through; anything else, keep going
```
**For a user who runs commands themselves (`firectl`):**
```bash
firectl deployment list
firectl deployment delete <DEPLOYMENT_ID>                  # add --ignore-checks if blocked
```
Lighter: `scale_to_zero` (min/max replicas = 0). Defaults: scale to zero after ~1h idle; min-0 deployments auto-deleted after 7 days idle. A scaled-to-zero deployment returns **`503 DEPLOYMENT_SCALING_UP`** on the first request — add retry/backoff.

### Recover orphaned spend (you lost the deployment name)

If a run's session ended and there is no manifest / no recorded ID, do not assume nothing is billing — scan the account. This is independent of any manifest:

```python
for d in client.deployments.list(page_size=100):   # enumerate ALL deployments
    print(d.name, d.state, d.base_model, d.replica_count)
#   -> replica_count > 0 is actively billing
for m in client.models.list(page_size=100, order_by="create_time desc"):
    print(m.name, m.create_time)                    # correlate the fine-tuned model
```

A dedicated Training API trainer may also still be live; list it read-only with
`firectl rlor-trainer-job list -a <ACCOUNT_ID>` when `firectl` is installed.

Then stop the spend after the user confirms:

```python
dep = client.deployments.get("<DEPLOYMENT_ID>")
client.deployments.update("<DEPLOYMENT_ID>", base_model=dep.base_model,
                          min_replica_count=0, max_replica_count=0)    # park
client.deployments.delete("<DEPLOYMENT_ID>", ignore_checks=True)       # hard stop
```

**For a user who runs commands themselves (`firectl`):**

```bash
firectl deployment list -a <ACCOUNT_ID>
firectl deployment update <DEPLOYMENT_ID> --min-replica-count 0 --max-replica-count 0   # park
firectl deployment delete <DEPLOYMENT_ID> --ignore-checks                                # hard stop
```

## Numerics alignment (why outputs drift)

Training and inference are different code paths; mismatched numerics cause logprob/output drift (and in RL, wasted rollouts):
- **Match precision/quantization** (FP8 / BF16 / FP4) between trainer checkpoints and the deployment shape.
- **Measure logprob divergence** on the same tokens.
- **MoE → Router Replay (R3):** divergence can come from the router picking different top-K experts. [Bind the sampler to the trainer and verify shared-storage R3](training-api.md#migrate-inline-r3-to-shared-storage). See [Numerics alignment](https://docs.fireworks.ai/fine-tuning/rl-rollout-integration#numerics-alignment).

## Benchmark: base vs fine-tuned

An absolute score means little without the before/after delta. Always compare the fine-tuned model against the base model on the **same held-out split**:

1. Run the **base model** on the eval split first (this is the baseline; do it before or during training so you're not blocked).
2. Run the **fine-tuned model** on the same split. Use SMI when it supports the adapter (per token, no deployment to tear down). Otherwise use preemptible when the installed CLI exposes it, or a bounded on-demand deployment.
3. Report the delta, per-label for classification (plus a confusion-matrix summary), and your evaluator/rubric score for open-ended tasks. A fine-tune that doesn't beat base on the held-out split is not ready, regardless of training loss.
4. Tear down the eval deployment when done. An SMI copy costs nothing while idle; unload it only to free a slot or when the user asks.

## Troubleshooting a failed or stuck job

Full field-observed error table, platform-vs-user triage, and debug steps are in [`error-reference.md`](error-reference.md). Deep Training API debugging lives in `references/` within this skill.

## Critical rules

- **Offer SMI first when SMI supports the adapter (base model, rank, no CMEK); otherwise on-demand.** Either one needs separate approval.
- **One adapter → live merge; many → multi-LoRA on a BF16 shape.**
- **Always tear down / `scale_to_zero` when done** — on-demand bills by GPU-second even when idle.
- **Align numerics before trusting outputs** (precision + logprob divergence + R3 for MoE).
- **Before assuming a Fireworks bug, check quota (a GPU ceiling) and billing (suspension = billing-side)** — different controls.
- **A bare "Internal error" or stuck-at-0% is unknown until evidence supports a side** — validate locally, gather method-specific status/progress/request evidence, then classify.
