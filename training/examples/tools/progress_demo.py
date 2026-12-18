"""Replay a made-up SFT run through :class:`TerminalProgress`, with no API calls.

Shows the terminal output, ``progress.jsonl``, and the live run page exactly as
a real run produces them, so they can be checked without an account or cost::

    python -m training.examples.tools.progress_demo
    python -m training.examples.tools.progress_demo --fail-at-step 3   # the error path

The run page opens in your browser; the "Run page" link it prints reopens it.
Press Ctrl-C to see a stopped run.
"""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from pathlib import Path

from training.utils.progress import TerminalProgress

_BASE_MODEL = "accounts/fireworks/models/muse-glimmer-30b"
_SESSION = "accounts/demo/trainingSessions/demo-session"
_MODEL = "accounts/demo/models/demo-tuned"
_EVAL_ROWS = 10


def _evaluate(
    progress: TerminalProgress, step: int, label: str, exact_match: float, answer_tokens: float, pause_s: float
) -> None:
    progress("evaluation_started", step=step, label=label)
    for _ in range(_EVAL_ROWS):
        time.sleep(pause_s / _EVAL_ROWS)
        progress("evaluation_rollout_finished", step=step)
    metrics = {"eval/exact_match": exact_match, "eval/examples": _EVAL_ROWS, "eval/mean_answer_tokens": answer_tokens}
    progress("evaluation_finished", step=step, label=label, metrics=metrics)


def run(*, run_dir: Path, steps: int, step_s: float, fail_at_step: int | None) -> int:
    progress = TerminalProgress(
        evaluation_samples=_EVAL_ROWS,
        accuracy_metric="eval/exact_match",
        accuracy_label="exact match",
        run_dir=run_dir,
        title="Demo SFT run",
    )
    with progress:
        progress(
            "run_started",
            method="sft",
            base_model=_BASE_MODEL,
            total_steps=steps,
            run_id="demo",
            stop_hint="Ctrl-C stops the demo.",
        )
        try:
            # A short wait shows the "Still connecting" line a full pool prints every 30 s.
            with progress.waiting(
                "Connecting to the training pool", hint="(Demo: no real pool.)", interval_s=max(step_s / 2, 0.05)
            ):
                time.sleep(step_s * 1.1)
            progress("session_started", session=_SESSION, run=None)
            _evaluate(progress, 0, "base", 0.2, 114.0, step_s)
            progress("training_started", step=1, total_steps=steps)
            for step in range(1, steps + 1):
                time.sleep(step_s)
                if step == fail_at_step:
                    progress("error", kind="unexpected", message=f"The run failed after step {step - 1} (demo).")
                    progress("stopped", reason="error", step=step - 1, message="Demo failure; nothing to resume.")
                    return 1
                loss = 1.9 * math.exp(-step / 3) + 0.25
                progress("step_finished", step=step, total_steps=steps, loss=loss, grad_norm=0.8 / step)
                if step % 4 == 0 and step < steps:
                    progress("checkpoint_saving", step=step)
                    time.sleep(step_s / 2)
                    progress("checkpoint_saved", step=step, ref=f"demo/checkpoints/step-{step}")
            _evaluate(progress, steps, "tuned", 0.7, 9.0, step_s)
            progress("promoting", model=_MODEL)
            time.sleep(step_s)
            progress("promoted", model=_MODEL)
        except KeyboardInterrupt:
            progress("stopped", reason="ctrl_c", message="Stopped with Ctrl-C (demo).")
            return 130
    progress.print_summary({"steps": steps, "training_session": _SESSION, "promoted_model": _MODEL})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--run-dir", type=Path, default=None, help="Default: a new temporary folder.")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--step-seconds", type=float, default=4.0)
    parser.add_argument("--fail-at-step", type=int, default=None)
    args = parser.parse_args(argv)
    run_dir = args.run_dir or Path(tempfile.mkdtemp(prefix="progress-demo-"))
    return run(run_dir=run_dir, steps=args.steps, step_s=args.step_seconds, fail_at_step=args.fail_at_step)


if __name__ == "__main__":
    raise SystemExit(main())
