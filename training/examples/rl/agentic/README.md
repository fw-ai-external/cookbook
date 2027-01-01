# Multi-turn Python and Modal agents

Use the dedicated sync or async RL recipe with an existing agent. The recipe
owns the sampler, prompt grouping, optimizer and weight publication. The
adapter runs one attempt per call. Every assistant turn contributes a separate
segment using its own rendered prompt, sampled tokens and behavior log
probabilities. The prompt, earlier turns and tool feedback are masked. All
segments share the verifier reward. This works with rewritten histories, at
the cost of repeated prompt computation.

## Try it without a deployment

From `training/`, use the Cookbook development environment with the SDK
version specified in `pyproject.toml`.

```sh
python -m pytest -q tests/unit/test_agentic.py
```

The tests run a real two-turn CLI against a loopback server and use a
deterministic sampler. They require neither Modal nor a Fireworks account.

## Python agent

Keep agent state local to each invocation. The example below simulates a
lookup and checks the final answer against a trusted value. Replace the
lookup with your tool dispatcher and record each input, result and observed
side effect. Never execute generated code in the trainer.

```python
from pathlib import Path

from training.recipes import async_rl_loop
from training.utils.rl.agentic import Audit, Score, agent_rollouts
from training.utils.rl.losses import has_reward_variance

async def agent(row, attempt):
    messages = [{"role": "user", "content": row["question"]}]
    first = await attempt.chat(messages)
    value = row["records"].get(first.message["content"].strip())
    attempt.record("lookup", query=first.message["content"], result=value)
    messages += [first.message, {"role": "user", "content": f"Lookup returned {value}. Answer with the value alone."}]
    return (await attempt.chat(messages)).message["content"].strip()

async def verify(row, answer, attempt):
    correct = answer == row["answer"]
    return Score(float(correct), {"answer_matches": correct})

def train(config, rows, renderer_name):
    root = Path(config.log_path) / "attempts"
    audit = Audit(root)
    factory = agent_rollouts(agent, verify, traces=root, renderer_name=renderer_name)
    return async_rl_loop.main(
        config, rows=rows, rollout_fn_factory=factory,
        dynamic_filter_fn=audit.track_filter(has_reward_variance),
        on_optimizer_step=audit.updated,
    )
```

Calling `train` with an `async_rl_loop.Config` provisions real resources and
can incur charges. Start with a small set of rows such as
`{"id":"a","question":"Give the lookup key for Rome, lowercase.","records":{"rome":"IT"},"answer":"IT"}`.
Use at least two completions per prompt. The variance filter discards
constant-reward groups. To keep them, pass `audit.track_filter(lambda g: True)`.
For synchronous training use `rl_loop.main` and its Config instead.

For a Python framework, replace its model callback with
`(await attempt.chat(messages, tools=tools)).message`. Use string content and
OpenAI function declarations. Choose a renderer that supports those tools.
See [adapters.py](adapters.py) for a Hermes bridge that accepts
`(row, destination, sample, shaped)`, calls `await sample(request, index)` and
returns a grade containing `reward` and `passed`. Supply the actual bridge and
its tool environment. This adapter runs the bridge on the trainer host.

## Modal CLI

Install `modal>=1.7,<2` separately and provide a Modal app and prepared image.
The image needs Python 3, the CLI and its offline dependencies, plus a
writable working directory. Use a fresh image without credentials. The
sandbox blocks external networking. A local HTTP relay sends model requests
over the Modal exec streams. The upstream API key stays in the trainer.

```python
from training.utils.rl.agentic import ModalAgent

agent = ModalAgent(
    app=app, image=image, workdir="/workspace",
    command=lambda row: ["my-agent", "--task", row["instruction"]],
    artifacts=("/workspace/result.json",),
)
```

Use this callable in place of the Python agent above. The verifier receives a
dictionary mapping requested paths to UTF-8 text. A missing artifact or
nonzero exit fails the attempt. Output and required artifacts are recorded
before sandbox termination. Hard termination can lose untransferred files.
Each artifact and request is limited to 8 MiB, with a 64 MiB aggregate relay
event budget. Set the recipe concurrency to fit your Modal quota.

The CLI must honor `OPENAI_BASE_URL` or `OPENAI_API_BASE` and use single-choice,
non-streaming POST requests to `/v1/chat/completions`. Only messages and
function tools are forwarded. Sampling options, model and renderer come
from the recipe. Streaming, images, custom response schemas, parallel
generations and other provider APIs need additional adapters. Only visible
messages, stdout/stderr and requested files are captured automatically.
Instrument private tool execution separately.

For mini-SWE-agent use `mini_swe_rollouts(app, image, check_patch, root,
renderer_name=...)` from [adapters.py](adapters.py) as the factory.
Prepare mini-SWE-agent v2, Git and a clean checkout at the same base
revision for every row in the image. Pass rows with an `instruction` string.
The async `check_patch(row, patch)` callback must verify the candidate in
an independent, disposable environment. Return a JSON-compatible mapping
with `reward`, `clean_replay_passed` and `modified_tests`, or None if ungraded.
Treat agent files and logs as untrusted. Never apply a patch on the host or
use an agent-written score as trusted evidence.

## Review and retention

```sh
python -m training.examples.rl.agentic.review /path/to/run/attempts
python -m training.examples.rl.agentic.review /path/to/run/attempts --flagged
```

Use one private root per run. Each attempt gets a fresh directory containing
`events.jsonl`. Inspect requests, replies, token IDs, masks, log probabilities,
tool events, verifier checks and flags. The recorder replaces the known
provider key and common credential fields. Token IDs, prompts, arbitrary
agent output and files written by external bridges can still reveal sensitive
data. Use synthetic inputs and restrict access. Disk usage grows with full
history length and number of turns.

Failures propagate to the recipe after logging. Unusable samples or exceeding
the turn budget drop the entire trajectory. An ungraded verifier returns
None. An interrupted attempt may have no terminal event. A returned attempt
can still be filtered out. The optional filter and optimizer observers append
`groups.jsonl` with attempt IDs, original group advantages and update
membership. Async versions refer to rollout submission. Sync versions are
null. The update observer runs after optimizer success and before publication
or checkpointing. Observer exceptions propagate. A missing record after a
crash cannot establish whether the optimizer ran. Inspect discrepancies
manually, especially when a shaped reward allows partial credit.

### Interpreting the example flags

The Hermes example marks a positive grade without a verified pass. When
the bridge reports action counts, it also marks repeated writes, premature
checks and invalid actions or audit mismatches regardless of reward. These
flags assume a single-action task. Replace them for tasks where multiple
writes are expected. An example flag never changes the training reward.
Malformed tool calls appear as dropped attempts with parser diagnostics
in the review output, separate from scored trajectories.
