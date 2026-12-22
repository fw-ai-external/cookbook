# Environment Setup

## Install

For released recipes and utilities, use Python 3.11 or newer and install from
PyPI into a virtual environment inside the project folder. Check the version
first: on macOS, `python3` is often 3.9, and the install then fails with unclear
pip errors. Use `python3.11` or `python3.12` when `python3` is older:

```bash
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "Python 3.11+ needed: use python3.11 or python3.12")' \
  && python3 -m venv .venv && .venv/bin/pip install --upgrade fireworks-training-cookbook
```

Many agents run each command in a new shell, where an activated environment
does not carry over, so call `.venv/bin/python` explicitly, including for the
Verify commands below. Python imports remain `training.*`; run a packaged
example as `.venv/bin/python -m training.examples.<path>`, for example
`.venv/bin/python -m training.examples.sft.muse_glimmer_starter plan --surface serverless`.

To read, run, or edit examples from a checkout, clone into the project folder
(not a hidden folder in the home directory; agent sandboxes and auto-approval
modes block writes outside the project) and install the source in an isolated
environment inside the checkout:

```bash
git clone https://github.com/fw-ai-external/cookbook.git
cd cookbook/training

# Option A: conda (environment inside the checkout)
conda create -p ./.conda python=3.12 -y && conda activate ./.conda
python -m pip install -e .

# Option B: uv
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .

# Option C: any Python 3.11+ and venv (check `python3 --version`; use python3.12 etc. if older)
python3 -m venv .venv && source .venv/bin/activate && pip install -e .
```

The cookbook requires `fireworks-ai>=1.2.48,<2`. `--pre` is not required.
The legacy `0.19.20` package does not contain `fireworks.training`; install the
cookbook dependencies above to upgrade.
Training requires Python 3.11+ (the setup examples use 3.12). The cookbook declares
its runtime and recipe dependencies directly in `pyproject.toml`.

## Credentials

The SDK reads `FIREWORKS_API_KEY` from the environment. Keep the key in a
`.env` file in the project folder (the folder the user started in, not a
cookbook checkout inside it):

1. Run the check in step 3. If it prints `key set`, the key is ready.
2. Otherwise:
   - If `git ls-files --error-unmatch .env` succeeds, `.env` is committed to
     git. Stop and tell the user: `.gitignore` does not untrack it, and a key
     saved there would be committed.
   - Add `.env` to `.gitignore`. If
     `grep -qE '^(export[[:space:]]+)?FIREWORKS_API_KEY[[:space:]]*=' .env`
     finds a key line, have the user put the key on that line. Otherwise add an
     empty `FIREWORKS_API_KEY=` line, creating the file if needed. Never
     overwrite `.env` or add a second key line.
   - Offer the user two ways to fill it in. Never ask for the key in chat. Do
     not have the user run `read -s` through the agent: it gets no input and
     saves an empty key.
     - **In the browser:** create a key at
       [app.fireworks.ai/settings/users/api-keys](https://app.fireworks.ai/settings/users/api-keys)
       (a scoped service-account key when possible), paste it after the `=` in
       their editor, and save.
     - **With firectl:** have the user run this one line in their own
       terminal, not through the agent (including Claude Code's `!`): firectl
       refuses to create keys inside an agent. Fill in both absolute paths:
       `<FIREWORKS_TRAINING_DIR>` is the installed `fireworks-training` skill
       folder (the one holding this `references/` folder), `<PROJECT_DIR>`
       the project folder. Show the command as is; don't copy the script into
       chat. [`scripts/save_api_key.sh`](../scripts/save_api_key.sh) signs in
       if needed, makes sure git ignores `.env`, creates a key that expires in
       30 days, and replaces the key line in `.env` without printing the key.
       The key belongs to firectl's default account. When the run uses another
       account, add its ID as a third argument.

       ```bash
       bash "<FIREWORKS_TRAINING_DIR>/scripts/save_api_key.sh" "<PROJECT_DIR>"
       ```

3. Load and check the key without printing it. Replace `<PROJECT_DIR>` with
   the project folder's absolute path, so the block works from any folder:

```bash
ENV_FILE="<PROJECT_DIR>/.env"
if [ -z "$FIREWORKS_API_KEY" ] && [ -f "$ENV_FILE" ]; then
  FIREWORKS_API_KEY="$(sed -nE 's/^(export[[:space:]]+)?FIREWORKS_API_KEY[[:space:]]*=//p' "$ENV_FILE" | tail -n 1 | sed -E 's/[[:space:]]+#.*$//' | tr -d "\"'[:space:]")"
  export FIREWORKS_API_KEY
fi
[ -n "$FIREWORKS_API_KEY" ] && echo "key set (${#FIREWORKS_API_KEY} characters)" || echo "key missing"
```

The block reads only the last `FIREWORKS_API_KEY` line (allowing `export`,
spaces or tabs, quotes, and a trailing `# comment`) and never runs the rest of
`.env`. A key already exported in the shell takes precedence. Because many
agents run each command in a new shell, put the block in the same command as
each SDK or cookbook script.

## Verify

Run these with the environment's interpreter: `.venv/bin/python` after a
PyPI install, or `python` inside an activated checkout environment.

```bash
python - <<'PYTHON'
import fireworks
from fireworks.training.sdk import FiretitanServiceClient

print(f"Fireworks SDK {fireworks.__version__}: {FiretitanServiceClient.__name__} is available")
PYTHON
python -c "import training.recipes.rl_loop, training.recipes.dpo_loop; print('Recipes OK')"
```

The recipe import check is intentional: a clean base install should run the
standard DPO/RL recipes without optional example-only packages such as
`eval-protocol`. Install the `dev` extra only when running tests or
eval-protocol examples.

For Harbor bundle packaging, verify that this SDK provides a compatible native
extension and regular runtime files. The packaging check rejects symlinked
installs such as `uv --link-mode symlink`.

```bash
python -c "from fireworks.training.sdk import TITOSidecar; TITOSidecar.runtime_files(); print('TITO native extension OK')"
```

The prebuilt native wheel supports Linux x86-64 with glibc 2.34+ and
CPython 3.11+. If your Linux or macOS environment installed the universal
wheel, you can build the extension from a compatible
[Fireworks Python SDK checkout](https://github.com/fw-ai-external/python-sdk).
With Cargo and a system linker available, run these commands from the SDK root
in the same Python environment as the Cookbook:

```bash
bash scripts/build_tito_extension.sh
python -m pip install -e '.[training-sdk]'  # Or: uv pip install -e '.[training-sdk]'
python -c "from fireworks.training.sdk import TITOSidecar; TITOSidecar.runtime_files(); print('TITO native extension OK')"
```

## Dev dependencies (tests, coverage)

```bash
uv pip install -e ".[dev]"   # or: python -m pip install -e ".[dev]"
python -m pytest tests/
```

## Upgrading the SDK

The required SDK range is declared in `training/pyproject.toml`. For a PyPI
installation, run
`python -m pip install --upgrade fireworks-training-cookbook fireworks-ai`.
Naming `fireworks-ai` upgrades the SDK too, within the cookbook's range;
`--upgrade` alone leaves an installed SDK that already fits the range as it is.
Once per session the skills check this for you
([SDK updates](skill-updates.md#sdk-updates)).
For an editable source installation:

```bash
cd cookbook/training
uv pip install --upgrade -e .
```

Then verify the installed version satisfies the declared range:

```bash
grep 'fireworks-ai' pyproject.toml
pip show fireworks-ai | grep Version
```
