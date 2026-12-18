# Fireworks Training Cookbook

Training recipes, examples, and agent skills for the
[Fireworks Training API](https://docs.fireworks.ai/fine-tuning/training-api/introduction),
built on the [Fireworks Python SDK](https://github.com/fw-ai-external/python-sdk)
(`fireworks.training.sdk`).

## Where to start

- **Running or planning training for a user:** read
  [`skills/GETTING-STARTED.md`](skills/GETTING-STARTED.md), then the skill that
  fits the request:
  - [`skills/research/`](skills/research/SKILL.md): the goal is clear but the
    method, data, or evaluation is not.
  - [`skills/configure/`](skills/configure/SKILL.md): plan, launch, monitor,
    evaluate, deploy, and tear down a run.
  - [`skills/debug/`](skills/debug/SKILL.md): a run is stuck, failed, or
    produced a poor model.
  - [`skills/migrate-tinker/`](skills/migrate-tinker/SKILL.md): port an existing
    Tinker SDK or cookbook loop to the native Fireworks SDK.
  - [`skills/fireworks-training/`](skills/fireworks-training/SKILL.md) holds the
    shared references the entry skills load. `skills/discover/` is a redirect
    for older installs.
- **Installing these skills:** follow the Install section of
  [`skills/GETTING-STARTED.md`](skills/GETTING-STARTED.md#install).
- **A first fine-tune:** `python -m examples.sft.train_sft_serverless --base-model accounts/fireworks/models/glm-5p3-flash --training-tier free`
  (from `training/`) runs a small SFT job on the free Serverless Training tier.
  [`training/examples/muse_glimmer/`](training/examples/muse_glimmer/README.md)
  is a paid alternative with a base-versus-tuned comparison.
- **Changing recipe or example code:** [`training/README.md`](training/README.md)
  explains the layout and where each kind of change belongs.

## Layout

- `training/`: the installable package (`fireworks-training-cookbook`).
  `recipes/` holds the training loops, `utils/` the shared pieces, `examples/`
  task code that calls a recipe, and
  `tests/` the unit and smoke tests.
- `skills/`: agent skills, packaged by `.claude-plugin/` and `.codex-plugin/`
  (Codex reads the version from its `plugin.json`; Claude Code's has none,
  so updates follow commits).
- `llms.txt`: canonical doc links for LLM readers.
- `case-studies/`: inference, retrieval, and coding-agent applications with
  their own prerequisites. These are separate from the installable training
  package. The independent `case-studies/training/` wheel depends on the Cookbook.
  Keep all study code and tests outside `training/`.
- `eval/`: evaluation packages, separate from the Training API cookbook.

## Setup and checks

Python 3.11 or newer.

```bash
cd training && uv pip install -e ".[dev]"   # or: python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
pytest tests/unit                            # from training/
```

After editing `skills/`, run from the cookbook root:

```bash
python skills/validate_skills.py
python skills/test_entry_points.py
python skills/test_research_configure_handoff.py
python -m unittest skills.configure.tests.test_cost_estimation_contract -v
```

## Rules for changes

- **Keep skills in sync with the protocol.** Any change to the Training API
  SDK, Tinker protocol, trainer or deployment payloads, checkpoint semantics,
  hotload flow, optimizer-step semantics, or the recipe/SDK compatibility
  contract must update the relevant docs in `skills/`. Delete or rewrite stale
  guidance rather than leaving it next to the new behavior.
- **Check claims against the source.** Facts in skills about pricing,
  promotions, defaults, quotas, or model availability should match the
  Fireworks docs or the control plane. Link the doc page when one exists.
- **Region placement.** Config classes keep an explicit `region` field for
  compatibility with existing runners, but cookbook code must not add
  `deployment_region`, hard-code default regions, infer region from
  accelerator or shape, or copy a trainer region into a hot-load deployment.
  Leave unset values unset so the backend trainer/deployment gateway can choose
  defaults and enforce colocation.
- **SDK first.** Agents act through the Fireworks Python SDK; `firectl` blocks
  agent mutations. Write skill steps as SDK calls, and give the `firectl`
  command only as the way a user runs that step themselves or as a read-only
  check.
- **Renderer changes need a renderer matrix row.** A PR that adds or changes a
  renderer (`training/renderer/`) must give every renderer name it adds or
  touches a `RendererCase` row in
  [`training/tests/unit/renderer_matrix.py`](training/tests/unit/renderer_matrix.py),
  with known HF divergences recorded in `renderer_expected_divergences.py`.
  When you touch a name listed in `UNMATRIXED_RENDERERS`, add its row and
  remove it from that set; never add names to it. Run
  `pytest tests/unit/test_renderer_matrix_coverage.py tests/unit/test_renderer_properties.py`
  from `training/`. Renderer QA CI enforces the coverage rules.
- **Skill size.** `skills/configure/SKILL.md` has a 240-line limit enforced by
  `validate_skills.py`. Put detail in a reference file and link it.

## Free Serverless training tier

- Serverless runs are `paid` by default. Set `training_tier="free"` on a recipe
  `Config`, `--training-tier free` on a serverless example, or
  `FIREWORKS_TRAINING_TIER=free` to make the next run free.
- Free covers GLM 5.3 Flash and Inkling 2 Small only, one active free run per
  account per model. Free runs have lower rate limits and are slower than paid
  runs, and they can wait behind paid work. Say so once in the plan.
  Deployments are still billed.
- When the user picks an eligible model, put `training_tier: free` in the plan
  by default and say the one-run-per-model limit. The plan approval enables it;
  never switch a run to paid without the user's approval.
- A refusal raises `fireworks.training.sdk.FreeTierError` and is not retried.
  Use its `reason` to decide what to do, not its message:
  - `FREE_TIER_CONCURRENCY_LIMIT`: a free run of this model is already active.
    Wait for it to finish, or rerun as paid.
  - `FREE_TIER_MODEL_NOT_ELIGIBLE`: pick an eligible model, or rerun as paid.
  - `FREE_TIER_NOT_AVAILABLE` or `FREE_TIER_NOT_ELIGIBLE`: this account can't
    use the free tier. Rerun as paid.
  - `PAYMENT_METHOD_REQUIRED`: the user must add a payment method, even for
    free runs.
  - `TRAINING_TIER_INVALID`: the tier must be `free` or `paid`.
- `FREE_TIER_RATE_LIMITED` (HTTP 429) is a normal retryable rate limit. The SDK
  logs one warning the first time it is hit.
- After a free run, report its wall time (recipes log it with the tier in the
  `Training complete` line). If the run paused for capacity or ran well past
  its estimate, add one line that a paid run would be faster.
- Never switch a run to paid without the user's approval.
- Details: <https://docs.fireworks.ai/fine-tuning/training-api/free-training>.

## Running jobs on a real account

Training jobs, deployments, and sampling cost money on the account behind
`FIREWORKS_API_KEY`. Show the user the plan and cost and get approval before
creating anything, never print or log the key, and only delete resources your
session created. The configure skill covers the full flow.

## Case-study contributions

Never add, upload or replace ZIPs, tarballs, compressed datasets, wheels or
other archives in the repository. Keep new data in versioned external storage
and record its URL, SHA-256, license and retrieval instructions. Only the six
existing v2 study ZIPs are grandfathered. Run `python -m unittest discover -s tests`
from the Cookbook repository root before submitting changes.
