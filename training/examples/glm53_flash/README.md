# GLM 5.3 Flash quickstart

Two short runs on Serverless Training, each with a before/after score on
held-out examples:

- **SFT:** classify financial news posts into 20 topics.
- **RL:** solve hard competition math (MATH level 5) at low reasoning effort.

| | |
|---|---|
| Base model | `accounts/fireworks/models/glm-5p3-flash` |
| Tokenizer | `zai-org/GLM-5.3-Flash` |
| Renderer | `glm53_flash` (SFT), `glm53_flash_low` (RL) |
| Public data | [Financial news topics](https://huggingface.co/datasets/zeroshot/twitter-financial-news-topic) (MIT) and [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) (MIT) |

Both runs use the free Serverless Training tier: training and the sampling done
during the run cost $0. The free tier allows one active run per account per
model, so run SFT and RL one after the other, and free runs use spare capacity,
so they can wait behind paid work. Deployments are billed at the live
rates on <https://fireworks.ai/pricing>. For SFT, `plan` shows what `launch`
will run before anything is created.

## Setup

```bash
git clone --depth 1 https://github.com/fw-ai-external/cookbook && cd cookbook/training
python3 -m venv .venv && source .venv/bin/activate && pip install -e .  # Python 3.11+
read -s FIREWORKS_API_KEY && export FIREWORKS_API_KEY  # never paste it into chat
export FIREWORKS_TRAINING_TIER=free  # both runs below train on the free tier
```

The cookbook needs Python 3.11 or newer. macOS's built-in `python3` is 3.9, so
check `python3 --version` and, if needed, create the venv with `python3.11` or
newer instead. Create the key at <https://app.fireworks.ai/settings/users/api-keys>. Every
command below reads the key and the tier from the environment, so run the
`read` and `export` lines again in each new terminal. Without
`FIREWORKS_TRAINING_TIER=free`, training and the evaluation sampling are billed
at the live rates.

## SFT: financial news topics

The helper downloads 500 posts from the public dataset and converts them to
chat JSONL. Each row asks for one of 20 topic labels as JSON, for example
`{"label": "Earnings"}`. The starter holds out 100 rows, trains a LoRA adapter
on 400, and scores the base and tuned models on the same 100.

```bash
RUN=finance-$(date +%Y%m%d-%H%M%S)  # use a fresh ID for every run
python -m examples.sft.example_datasets --example finance-news
python -m examples.sft.muse_glimmer_starter prepare --model glm-5p3-flash --file finance-news.jsonl \
  --run-id $RUN --n-eval 100 --n-train 400
python -m examples.sft.muse_glimmer_starter plan --model glm-5p3-flash --file finance-news.jsonl \
  --run-id $RUN --n-eval 100 --n-train 400 --batch-size 32 --lora-rank 16 --max-eval-tokens 4096
python -m examples.sft.muse_glimmer_starter launch --model glm-5p3-flash --file finance-news.jsonl \
  --run-id $RUN --n-eval 100 --n-train 400 --batch-size 32 --lora-rank 16 --max-eval-tokens 4096
```

`prepare` is local and free: it writes the train and holdout splits and prints
one rendered example. `plan` is read-only. `launch` trains, scores both models,
and writes metrics, predictions, and `summary.json` to `muse_starter_logs/$RUN/`.

**What to expect:** a run usually takes 5 to 10 minutes, longer when
Serverless Training is busy. The clearest change is the answer format: the
tuned model answers with the label directly instead of reasoning first, so it
uses far fewer output tokens. Exact match usually changes by only a few points;
with 100 held-out rows, a change that size is within run-to-run noise. Most remaining
misses are between related labels, such as Energy | Oil and Macro, or Stock
Commentary and Markets.

The tuned checkpoint is promoted to
`accounts/<account>/models/glm-starter-sl-$RUN`; pass `--no-promote` to skip.
To sample the tuned adapter after the run ends, use the
`create_sampling_client(model_path=...)` line the summary prints (also
`sampler_checkpoints.tuned` in `summary.json`). The `starter-step-<N>`
checkpoints printed during training only resume a stopped run and cannot be
sampled. See the [Muse Glimmer guide](../muse_glimmer/README.md) for
checkpoints, resuming a stopped run, and the chat JSONL format for your own data.

## RL: MATH level 5 at low reasoning effort

At its default (Max) reasoning effort, GLM 5.3 Flash already solves most
standard math benchmarks, so RL has little to improve. At low effort it solves
only a little over half of MATH level 5 problems, which leaves room to climb.

```bash
python -m examples.rl.deepmath.prepare_math --output math_level5.jsonl
python -m examples.rl.deepmath.train_deepmath_serverless \
  --base-model accounts/fireworks/models/glm-5p3-flash \
  --tokenizer-model zai-org/GLM-5.3-Flash --renderer-name glm53_flash_low \
  --dataset math_level5.jsonl --eval-rows 32 --max-rows 192 \
  --prompt-groups-per-step 16 --completions-per-prompt 4 \
  --max-completion-tokens 4096 --max-seq-len 8192 \
  --lora-rank 16 --lora-alpha 32 --evaluation-interval 2 --run-dir ./math_rl
```

`prepare_math` writes 32 held-out problems from the MATH test split, then 192
training problems from the train split. The run samples 4 answers per problem,
rewards a correct `\boxed{}` answer, and scores the 32 held-out problems every
2 steps. The `glm53_flash_low` renderer puts `Reasoning Effort: Low` at the
start of every prompt, the same line serving adds for `reasoning_effort: "low"`.

**What to expect:** a run usually takes 20 to 40 minutes, longer when Serverless
Training is busy; most of the time goes to sampling answers. Held-out accuracy
should rise over the run. Problems where all 4 answers score the same teach
nothing and are skipped, so a run takes up to 12 steps.

The RL script leaves its training session open when it finishes. Delete it
(see [Cleanup](#cleanup)) before you start another free GLM 5.3 Flash run;
while its run is still active, the free tier refuses a new one.

## Deploy and call the RL model

The RL run writes `math_rl/result.json`. This script promotes the run's final
checkpoint to a model, deploys it on one replica, sends one request, and
deletes the deployment. The deployment takes about 10 minutes to start and is
billed per GPU-hour while it runs.

```python
import json, os, time
from fireworks import Fireworks
from fireworks.training.sdk import FireworksClient

BASE = "accounts/fireworks/models/glm-5p3-flash"
MODEL_ID = "glm-math-low"  # use a new ID for each run
READY_TIMEOUT_S = 3600  # give up if the deployment isn't ready within an hour
POLL_INTERVAL_S = 30
account = next(iter(Fireworks().accounts.list(page_size=1))).name.split("/")[-1]
client = Fireworks(account_id=account)

# Promote the run's final checkpoint to a model.
result = json.load(open("math_rl/result.json"))
fw = FireworksClient(api_key=os.environ["FIREWORKS_API_KEY"])
snapshot = result["final_sampler_snapshot"].split("/")[-1]
ckpt = next(
    c for c in fw.list_training_session_checkpoints(result["training_session"]) if c["name"].endswith(snapshot)
)
fw.promote_session_checkpoint(name=ckpt["name"], output_model_id=MODEL_ID, base_model=BASE)
model = f"accounts/{account}/models/{MODEL_ID}"

# Deploy it on one replica. The deployment is billed until it is deleted, so
# delete it even if a step below fails.
shape = client.deployment_shape_versions.match_for_model(model).deployment_shape_versions[0].name
dep = client.deployments.create(
    base_model=model,
    deployment_id=MODEL_ID,
    deployment_shape=shape.split("/versions/")[0],
    min_replica_count=1,
    max_replica_count=1,
)
try:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while (state := client.deployments.get(MODEL_ID).state) != "READY":
        if state == "FAILED" or time.monotonic() > deadline:
            raise RuntimeError(f"deployment {MODEL_ID} did not become ready: {state}")
        time.sleep(POLL_INTERVAL_S)

    # Call it at the effort it was trained with.
    response = client.chat.completions.create(
        model=f"{model}#{dep.name}",
        messages=[
            {"role": "system", "content": "Solve the problem step by step. Put your final answer inside \\boxed{}."},
            {"role": "user", "content": "What is the sum of the roots of x^2 - 5x + 6 = 0?"},
        ],
        reasoning_effort="low",
    )
    print(response.choices[0].message.content)
finally:
    # Within an hour of a request, deletion needs ignore_checks.
    client.deployments.delete(MODEL_ID, ignore_checks=True)
```

Send `reasoning_effort="low"` with every request to this model. Without it,
serving uses the default effort, Max, and the prompt no longer matches the one
the model was trained on. In our test, answers without it were about 10 times
longer and some hit the 4,096-token limit.

The same steps deploy the SFT model: skip the promotion (the starter already
promoted it to `glm-starter-sl-$RUN`) and leave out `reasoning_effort`. See
[Deploying fine-tuned models](https://docs.fireworks.ai/fine-tuning/deploying-loras)
for other options.

GLM 5.3 Flash LoRAs can also run on serverless, billed per token with no
deployment, through
[Specialized Model Inference](https://docs.fireworks.ai/serverless/specialized-model-inference/overview).
It is in Preview, and an account needs access before it can load an adapter.

## Cleanup

```bash
python -m examples.sft.muse_glimmer_starter cleanup --model glm-5p3-flash --run-id $RUN
```

This deletes the promoted SFT model if it exists. To delete the RL model, run
`client.models.delete(MODEL_ID)` with the client from the script above.
If the deploy script stops before its `finally` block runs (for example, if
`deployments.create` fails after the deployment was saved), check
`client.deployments.list()` and delete any leftover deployment with
`client.deployments.delete(MODEL_ID, ignore_checks=True)`.
The SFT starter deletes its own training session. Delete the RL run's session
with the `training_session` name in `math_rl/result.json`:

```python
import json, os
from fireworks.training.sdk import FireworksClient

session = json.load(open("math_rl/result.json"))["training_session"]
FireworksClient(api_key=os.environ["FIREWORKS_API_KEY"]).delete_training_session(session)
```

If the RL script stopped with an error, it writes no `result.json`; the session
name is on the `session_started` line of `math_rl/progress.jsonl`
(`grep session_started math_rl/progress.jsonl`).

Listing and promoting checkpoints keep working after you delete the session
while its records and checkpoints remain, but they can be removed, so promote
any checkpoint you want to keep soon after training.
