# Execution notes

Practical details that make a real run go smoothly. Each came from a live run.
Apply them while working; in replies, report what you checked and found
rather than restating these notes.

Environment and credential setup is in `sdk-setup.md` and `getting-started.md`.

## Model and data checks

- Confirm that the model supports your training method in the
  [fine-tuning model guide](https://docs.fireworks.ai/fine-tuning/finetuning-intro.md).
- Training API recipes read your input files directly. For a Managed migration,
  use the original training and evaluation files. Inspect one rendered example
  before launch.

## Resource IDs

Create calls can hang. Give the client a timeout
(`Fireworks(account_id=..., timeout=120)`); if a create times out, `get` the
planned ID before retrying, and retry with the same ID only if it does not
exist.

For a new run, choose a fresh log directory and output model ID. When
reporting losses, verify the log belongs to the intended recipe run.

On busy shared accounts, list with a `filter` (for example
`base_model="accounts/fireworks/models/muse-glimmer-30b"`) and a small
`page_size`; unfiltered lists can fail with a message-too-large error.

## Resolved configuration

The plan gives concrete values. Always set the LoRA rank explicitly (8 or 16
for a first run). When a value is resolved at run time, write "resolved at
run" rather than guessing, then read it back from the run's logged metrics and
report it.

## Monitoring a serverless run

- Serverless Training API sessions draw from a per-account, per-base-model
  concurrent-run quota. A create rejected with 429 "maximum concurrent
  serverless training runs" is waiting on that quota, not broken. Sessions do
  not appear in job lists and release their slot only when the run becomes
  terminal after the session expires (see the docs' serverless capacity
  section), so an open or recently closed session of yours can hold it. Quote
  the error, explain the wait, and do not guess whose run holds the slot.
  Never cancel another run to free the slot without approval.
- To follow a background run, write its output straight to a log file and read
  the file. Piping through `grep` or `tee` buffers output, so a healthy run can
  look silent; use `python -u` and `grep --line-buffered` if you must filter.
- The serverless examples write `progress.jsonl` and `run.html` to the run
  directory: the Muse Glimmer starter, `examples/sft/train_sft_serverless.py`
  and `examples/dpo/train_dpo_serverless.py` (in `--log-path`, with the detailed
  log and the recipe's JSON metrics lines in `train.log`), and the DeepMath
  serverless RL example. A script that
  calls `sft_loop.main` or `dpo_loop.main` gets the same through
  `run_with_progress(main, config, run_dir=..., method=..., title=...)` from
  `training.utils.progress`. It records `run_started`, prints the run page
  link, and marks how the run ended. A bare `TerminalProgress`
  passed as `progress_fn` does none of that. `progress.jsonl` has
  one JSON object per event, written as it happens: `t`, `elapsed_s`, `event`,
  and the event's fields. Read the lines added since your last check instead
  of sleeping and rereading the console log. A resumed Muse launch appends to
  the same file, so read from the last `run_started` row; earlier rows and
  their links belong to earlier attempts. The events that matter:
  - `session_started`: connected to the training pool. Until then, the Muse
    starter writes a `waiting` line every 30 seconds with `waited_s`. On SFT the
    SDK keeps retrying while the pool is full, so a long wait is not a failure;
    tell the user how long it has been.
  - `step_finished`: `step`, `total_steps`, and `loss` (SFT) or `reward` (RL),
    plus `grad_norm`. Report these numbers.
  - `checkpoint_saved` (`ref`), `evaluation_finished` (`metrics`), `promoting`
    and `promoted` (`model`). Tell the user before promotion finishes, not after.
    A `checkpoint_saved` `ref` resumes training only; never offer it for
    `create_sampling_client`.
  - `error` (`kind`, fixed `message`, `advice` on what to try for common HTTP
    statuses and for no training capacity, `detail` with the error's text or HTTP status) and `stopped`
    (`reason`, a `message` with the resume command, and the Muse starter's
    `resume_command` alone). The full traceback is in the console.
  - `run_finished`: `duration_s`, `steps`, `final_loss` or `final_reward`,
    `model`, `sampler_checkpoint` (the Muse starter's tuned adapter, which
    `create_sampling_client` loads; the page shows it when nothing was
    promoted), `accuracy`. `cost` is null; report cost per the cost rules.
    `steps` 0 means nothing trained: the terminal and page say so instead of
    "Done".
- `run.html` updates every 5 seconds and shows the step, what the script is
  doing now (with a progress bar and the evaluation count, which
  `progress.jsonl` leaves out), an estimate of the training or evaluation time
  left, when the script last made progress, the loss or reward chart with
  held-out eval loss as dots, a before-and-after evaluation table (a chart
  once there are 3 or more evaluations), the trained model ID, errors with
  what to try, the resume command, and recent events. The script rewrites the
  page every 30 seconds even without progress. After 5 minutes without
  progress the page warns that the script is still waiting on Fireworks; after
  90 seconds without a rewrite it says the script may have been closed. The script prints one `Run page:` link (a `file://` link) at
  the start and again at the end; the `run_started` row has it as `page_url`.
  The same link works during the run and after the script exits. As soon as
  it appears, send the user a message with it before you start monitoring;
  don't wait for the run to finish. Repeat it in the final report. Write it as
  plain text, not in backticks, so it stays clickable. On a
  desktop session the script also opens the page in the browser and prints
  "Opened in your browser"; then tell the user the page is open. Over SSH or
  in CI it opens nothing, and the link only opens on the machine that ran the
  script. `FIREWORKS_OPEN_RUN_PAGE=0` turns the browser tab off. Some
  terminals open a `file://` link as a text file; if the user says the link
  shows code, run `open <path>` (macOS) or `xdg-open <path>` (Linux) to show
  it in a browser. The page shows "No update" when the script has written
  nothing for 3 minutes.
- Ctrl-C stops the starter. Once it is connected, it prints a `launch` command
  that continues from the newest checkpoint, or says there is none. Once its
  service client exists, the starter releases the training slot on Ctrl-C, an
  error, or a successful promotion, so that command can start at once. A run that finishes with `--no-promote` or
  without a promotable checkpoint leaves its session to expire when idle. A
  script killed without cleanup keeps the slot until its session expires, up to
  about 15 minutes.

## Free-tier runs

- Free runs (`training_tier="free"`) have lower rate limits and are slower than
  paid runs, and they can wait behind paid work. Say this once in the plan,
  without numbers.
- The SDK logs one warning when it creates a free run, names the free tier when
  a free run pauses for capacity, and logs `Free tier rate limit hit; retrying.`
  the first time the free rate limit is hit. These are expected; the run keeps
  going.
- After a free run, report its wall time: `duration_s` from `run_finished`, or
  the `wall time` in the recipe's `Training complete` log line, which also
  names the tier. If the run paused for capacity or ran well past its estimate,
  add one line that a paid run would be faster. Never rerun as paid without the
  user's approval.

## Reporting what still costs money

Name only documented facts. The serverless docs say checkpoint storage is
currently included at no charge. No public page states a storage price for
promoted LoRA models, so say the model stays on the account and that no
storage charge is documented, rather than calling it free. A free-tier run
(`training_tier="free"`) costs `$0` for training and in-session checkpoint
sampling. On a paid run, report in-session evaluation sampling as its own cost
line (estimated or unverified). On-demand
deployments bill per GPU-hour while replicas are running.

## Evaluation

Read training and evaluation metrics from the recipe's run log or configured
Weights & Biases run before reporting. If eval loss
rose, say so plainly and treat it as a warning, then look at learning rate,
steps, data size, duplicates, and masking. Judge success against the approved
held-out task metric and baseline, since loss and accuracy can move apart.
Use the same decoding settings (`max_tokens`, temperature, stop sequences) for
base and tuned. Before reporting a surprising number (for example a 0% base),
read a few raw outputs and count unterminated samples (`termination.is_clean`
false): those ran out of `max_tokens` and measure the budget, not the model. Keep per-example raw outputs and predictions for base and tuned on the same holdout so you can
report a paired comparison (for example an exact McNemar test) and intervals,
not only two means. The starter's serverless path writes
`predictions_base.jsonl`, `predictions_tuned.jsonl`, and a `paired` block in
`summary.json`. Its `sampler_checkpoints` block has the base and tuned sampler
paths. Give the user those for sampling after the run, not a `starter-step-N`
reference.
