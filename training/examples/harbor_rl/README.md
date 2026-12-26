# Harbor agentic RL

Each agentic RL rollout runs as a Harbor trial with a mandatory isolated TITO
sidecar on local Docker or a prepared E2B template. The rollout rejects
unsupported environments before provisioning a sandbox. Training runs in
the client process. Use the [remote sandbox performance preflight](../../../skills/fireworks-training/references/rl-agentic.md#remote-sandbox-performance-preflight)
to measure valid rollout throughput and tail latency before increasing E2B concurrency.

The layers are separate so each can change on its own:

| Layer | Location | Responsibility |
| --- | --- | --- |
| Entry points | `train_opencode.py`, `train_pi.py`, `tasks/*/train.py` | Task rows + a harness `make_rollout_fn` bound to its settings with `functools.partial` + recipe `Config` + `main` |
| Shared CLI | `common.py`, `records.py` | Flags, typed `HarborSettings` (`harbor_settings`), sampling-only scoring, run records |
| Tasks | `tasks/` | `dabstep/`, `terminal_bench/`, `textworld/`, `deep_swe/` (preparation), `mimo/` |
| Harnesses | `harnesses/` | `pi/`, `opencode/`, `mini_swe/`, `mimoagent/`: run the agent in the sandbox as a `HarborHarness` |
| Harbor + TITO | `tito/` | `HarborRollout` (retries, admission, materialization), the trial, the environment-local sidecar, exact-token trajectories, artifacts, cleanup |
| Training loop | `recipes/async_rl_loop.py`, `recipes/experiment/async_rl_loop_serverless.py` | Fan out rollouts, group, compute advantages, optimize |

| Entry point | Harness × task | Loop |
| --- | --- | --- |
| `train_opencode.py` | OpenCode × any Harbor dataset | dedicated |
| `train_pi.py` | Pi × 450-task DABstep split (E2B) | dedicated |
| `tasks/textworld/train.py` | Pi × frozen TextWorld cooking games (E2B) | dedicated |
| `tasks/dabstep/train.py` | OpenCode × pinned DABstep with adaptive selection | serverless |
| `tasks/terminal_bench/train.py` | OpenCode × Terminal-Bench 2.0 | serverless |

Add a task under `tasks/` or a harness under `harnesses/`; do not add another
training stack. The sidecar is harness-neutral: parsing, events and process
behavior stay inside the harness. Contracts (ownership, exact tokens,
renderers, artifacts) are in
[`rl-agentic.md`](/skills/fireworks-training/references/rl-agentic.md); shared
training controls in
[`rl-async.md`](/skills/fireworks-training/references/rl-async.md).

For an E2B task whose isolated TITO interpreter uses musl, build the native
TITO extension from the same `fireworks-ai` source version as the runner. Give
`TITOSidecarSettings` both `musl_native_extension` and `musl_libgcc` paths.
The extension must have `$ORIGIN` in its RUNPATH so it loads the bundled
`libgcc_s.so.1` beside it. The sidecar bundle hashes both files and selects
the musl extension before importing the SDK; glibc runtimes keep the SDK wheel's
extension. Store the built libraries outside this repository with their source
version and SHA-256 recorded by the calling recipe.

Runners also own task-image preparation. Dataset inspectors return source
identity and content; they do not select an installer or pin an agent version.
For example, a `train.py` can assemble DeepSWE and Pi before loading rows:

```python
from functools import partial
from training.examples.harbor_rl.preparation import prepare_harbor_tasks
from training.examples.harbor_rl.tasks.deep_swe.dataset import inspect_deep_swe
from training.examples.harbor_rl.harnesses.pi.constants import PINNED_PI_VERSION
from training.examples.harbor_rl.harnesses.pi.prepare_tasks import prepare

manifest = prepare_harbor_tasks(
    source_repository / "tasks", prepared_root, run_dir / "preparation.json",
    source_manifest=inspect_deep_swe(source_repository),
    prepare_tasks=partial(prepare, version=PINNED_PI_VERSION),
    harness={"name": "pi", "version": PINNED_PI_VERSION},
)
# Load task rows from prepared_root, then pass them and the selected harness's
# rollout factory to the existing recipe main(config, ...).
```

Any compatible installer callable can be passed, including one without a
version argument; no dataset-side harness registry is needed. Pi and OpenCode
installer CLIs also accept optional `--manifest` for generic Harbor datasets.
`train_opencode.py --prepare-harbor-tasks --harbor-dataset ./local-tasks`
uses the same interface before loading training/evaluation rows and writes
`run-dir/preparation.json`; omitting the flag keeps the prepared/registry path.

**Precompile task dependencies.** If a tool repeatedly compiles the same
dependencies when a task starts, add the tool's precompile step to your custom
task image build. Keep the compiled output in the final image and use the same
toolchain and target architecture at runtime. Verify reuse with a fresh
sandbox. For E2B, build the task and its Compose peer images separately,
load them on the runner, and reference them by image ID or digest in
`task.toml` and Compose.
The runner packages these images into a reusable E2B template. For local
Docker, use the same prebuilt image workflow for third-party tasks or
builds that need downloads. Local offline builds disable networking for
Dockerfile `RUN` instructions and still depend on the Docker daemon's
network policy for resolving build inputs. For SWE-bench Verified and similar
benchmarks whose verifier invokes `uv run` with inline script dependencies or
editable `pip install -e .` inside the offline TITO sandbox, pass
`offline_verifier_cache=True` to `tito.prepare_tasks.prepare_with_installer` /
each harness's `prepare(..., offline_verifier_cache=True)` (or
`--offline-verifier-cache` on the CLI) to prewarm the `swebench` verifier cache
at image build time and set `UV_OFFLINE=1 PIP_NO_BUILD_ISOLATION=0 PIP_NO_INDEX=1`
(off by default, idempotent across repeated runs).

Sampling settings in `RolloutSetup.sample_kwargs` are authoritative for MiMo,
Mini-SWE, Pi and OpenCode: the shared TITO sidecar overrides agent-supplied
`temperature`, `top_p` and `top_k` before calling the sampler. `top_k=0` disables
top-k. Omitted fields retain request/service defaults. No harness-specific
inheritance flag or task-image rebuild is needed to change these settings.

For MiMo coding images, `tasks.mimo.sanitize.sanitize_rootfs` rebuilds an
exported root filesystem from a pinned Git base, with one clean commit,
normalized timestamps and no original object store. It retains only explicitly
listed dependency directories inside the checkout. Import the output archive
or unpack it onto a clean OS base; do not layer it over the upstream image.
Audit retained dependencies and other source copies, then require empty-patch
failure and reference-patch success in a fresh verifier before freezing tasks.
Missing candidate artifacts raise a collection/transfer error without a reward;
an existing empty patch is graded normally.
Pass the sanitizer's `dependency_dirs` to the fresh-verifier task instance so
capture omits untracked dependency files while retaining all tracked changes.
Duplicate archive paths are rejected. These controls require adversarial leak
and grader-bypass checks; they do not certify the upstream dataset as hack-free.

MiMo, Pi, OpenCode and Mini SWE CLI runs use a detached process and short status polls.
Transport retries reuse the same invocation; timeout or cancellation stops its
process group. Full agent output remains in the trial log, with a bounded tail
used for exit diagnostics.
