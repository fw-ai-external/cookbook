"""Terminal status line, event log, and live run page for training scripts.

A recipe or script reports progress by calling ``progress_fn(event, **fields)``
at phase boundaries (see
:func:`training.recipes.experiment.async_rl_loop_serverless.main` and
``examples/sft/muse_glimmer_starter.py``). :class:`TerminalProgress` turns
those events into a spinner with one status line, plus a permanent line for
each milestone::

    with TerminalProgress(accuracy_metric="eval/accuracy", run_dir=run_dir) as progress:
        result = async_rl_loop_serverless.main(cfg, ..., progress_fn=progress)
    progress.print_summary(result)

Without a terminal (CI, output redirected to a file) it prints one plain line
per phase change instead of animating.

With ``run_dir`` it also appends every event to ``<run_dir>/progress.jsonl``,
one JSON object per line, flushed as it is written, and rewrites
``<run_dir>/run.html``, a page that updates itself while the run is going.
It prints one ``file://`` link to the page, the same at the start and the end,
and opens the page in the browser when the run starts on a desktop session
(not over SSH or in CI; ``FIREWORKS_OPEN_RUN_PAGE=0`` turns that off). The page
keeps working after the script exits. Agents read the JSONL file; people open
the page. Each line has ``t`` (UTC
ISO time), ``elapsed_s``, ``event``, and the event's fields.

The page also shows what the terminal's status line shows (evaluation counts
included, which the JSONL file leaves out) and when the script last made
progress. While the script runs it rewrites the page at least every
``HEARTBEAT_S`` seconds, so the page can tell a slow call apart from a script
that is no longer running.

Events and their fields (all optional unless the recipe always sends them):

- ``run_started``: method (``sft``/``rl``), base_model, total_steps, run_id,
  stop_hint, plus page_url (the run page's ``file://`` link)
- ``session_starting``: base_model; ``waiting``: phase, waited_s, hint
- ``session_started``: session, run (the script is connected to the pool)
- ``phase``: name (what the script is doing now)
- ``training_started`` / ``step_started``: step, total_steps
- ``step_finished``: step, total_steps, loss (SFT) or reward (RL), plus any
  other numeric metrics such as grad_norm
- ``checkpoint_saving`` / ``checkpoint_saved``: step, ref (the resumable DCP
  reference from ``save_state``; it resumes training only, and
  ``create_sampling_client`` cannot load it)
- ``evaluation_started`` / ``evaluation_finished``: step (0 is the original
  model), label (``tuned`` marks the evaluation of the finished model), metrics
- ``promoting`` / ``promoted``: model
- ``error``: kind, message, hint, advice (what to try, by HTTP status), detail
- ``stopped``: reason, step, message, checkpoint, resume_command
- ``run_finished``: duration_s, steps, final_loss, final_reward, model,
  accuracy, session, cost (always null for now)
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import sys
import threading
import time
import webbrowser
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, TextIO

from rich.console import Console
from rich.style import Style
from rich.table import Column
from rich.text import Text
from rich.progress import Progress, SpinnerColumn, TaskID, TextColumn, TimeElapsedColumn

from training.utils.errors import UserConfigError
from training.utils.logging import send_metrics_json_to_log
from training.utils.run_page import RELOAD_S, write_run_page
from training.utils.termination import TerminatedBySignal

__all__ = [
    "ProgressFn",
    "TerminalProgress",
    "error_advice",
    "error_label",
    "format_duration",
    "log_to_file",
    "progress_stop",
    "run_with_progress",
    "safe_progress",
    "session_and_run",
]

logger = logging.getLogger(__name__)

PROGRESS_FILE = "progress.jsonl"
RUN_PAGE_FILE = "run.html"
# How often ``waiting`` prints a "still waiting" line.
WAITING_INTERVAL_S = 30.0
# Without a terminal, how often rollout and evaluation counts may print a line.
_COUNTER_LINE_INTERVAL_S = 30.0
# Set to 0 to keep the run page from opening in the browser.
OPEN_RUN_PAGE_ENV = "FIREWORKS_OPEN_RUN_PAGE"
# How long the run waits for the browser to accept the page before going on without it.
_BROWSER_LAUNCH_WAIT_S = 2.0
# While the script runs, it rewrites the run page at least this often, so the page knows it is alive.
HEARTBEAT_S = 30.0


class ProgressFn(Protocol):
    def __call__(self, event: str, /, **fields: Any) -> None: ...


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


# Without a terminal these events print no status line: counters would print one
# line per rollout, and milestones already print their own line.
_QUIET_EVENTS = frozenset(
    {
        "rollout_finished",
        "groups_ready",
        "evaluation_rollout_finished",
        "session_started",
        "step_finished",
        "evaluation_finished",
        "run_started",
        "waiting",
        "checkpoint_saved",
        "promoting",
        "promoted",
        "error",
        "stopped",
        "run_finished",
    }
)
# Per-rollout counters: shown in the status line, never written to the event log.
_COUNTER_EVENTS = frozenset({"rollout_finished", "groups_ready", "evaluation_rollout_finished"})
_SAMPLING = "sampling"
_TRAINING = "training"
_WAITING = "waiting for evaluation"
_PUBLISHING = "publishing new weights"
# Phases shown after a "Step k/N:" prefix.
_STEP_PHASES = frozenset({_TRAINING, _WAITING, _PUBLISHING})


class TerminalProgress:
    """Spinner, status line, event log, and run page; also a valid ``progress_fn``.

    ``evaluation_samples`` is the number of rollouts or examples in one
    evaluation, shown as ``24/64``. ``accuracy_metric`` names the evaluation
    metric printed as a percentage after each evaluation and in the final
    summary. ``run_dir`` turns on ``progress.jsonl`` and ``run.html``;
    ``open_page=False`` keeps the page from opening in the browser.
    """

    def __init__(
        self,
        *,
        evaluation_samples: int | None = None,
        accuracy_metric: str | None = None,
        console: Console | None = None,
        run_dir: str | Path | None = None,
        title: str | None = None,
        accuracy_label: str = "accuracy",
        open_page: bool = True,
    ) -> None:
        self.evaluation_samples = evaluation_samples
        self.accuracy_metric = accuracy_metric
        self.accuracy_label = accuracy_label
        self.console = console or Console(stderr=True)
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.title = title
        self.session: str | None = None
        self.run: str | None = None
        self.model: str | None = None
        self.evaluations: dict[int, Mapping[str, Any]] = {}
        self._animate = self.console.is_terminal and not self.console.is_dumb_terminal
        self._lock = threading.RLock()
        self._progress: Progress | None = None
        self._task: TaskID | None = None
        self._started_at = time.monotonic()
        self._started_wall = time.time()
        self._method = "rl"
        self._phase = ""
        self._step = 0
        self._total_steps = 0
        self._step_started_at = self._started_at
        self._groups_ready = 0
        self._groups_target = 0
        self._rollouts = 0
        self._evaluation_step: int | None = None
        self._evaluation_label: str | None = None
        self._evaluation_started_at = self._started_at
        self._evaluation_started_wall = self._started_wall
        self._evaluation_rollouts = 0
        self._last_printed = ""
        self._last_printed_at = self._started_at
        self._last_loss: float | None = None
        self._last_reward: float | None = None
        self._log: TextIO | None = None
        self._recorded: list[dict[str, Any]] = []
        self._recording = self.run_dir is not None
        self._open_page = open_page
        # Wall time of the last event or counter, and when the page was last written.
        self._progress_wall = self._started_wall
        self._page_written_at = 0.0
        self._heartbeat: threading.Thread | None = None
        self._closed = threading.Event()

    def __enter__(self) -> TerminalProgress:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def progress_file(self) -> Path | None:
        return self.run_dir / PROGRESS_FILE if self.run_dir is not None else None

    @property
    def run_page(self) -> Path | None:
        return self.run_dir / RUN_PAGE_FILE if self.run_dir is not None else None

    @property
    def page_url(self) -> str | None:
        """The run page's ``file://`` link, the one printed at the start and the end."""
        return self.run_page.resolve().as_uri() if self.run_page is not None else None

    def close(self) -> None:
        self._closed.set()  # ends the heartbeat
        with self._lock:
            if self._progress is not None:
                self._progress.stop()
                self._progress = None
            if self._log is not None:
                self._log.close()
                self._log = None

    def __call__(self, event: str, /, **fields: Any) -> None:
        with self._lock:
            # A "still waiting" notice refreshes the page but is not progress, so a long
            # wait for the pool still shows the no-progress warning.
            if event != "waiting":
                self._progress_wall = time.time()
            counter = event in _COUNTER_EVENTS
            recorded = not counter and self._record(event, fields)
            handler = getattr(self, f"_on_{event}", None)
            if handler is not None:
                handler(**fields)
                self._refresh(significant=event not in _QUIET_EVENTS, counter=counter)
            # After the handler, so the page matches the status line. Counters are not in the
            # event log, so the page shows them, at most once per page reload.
            if recorded or (counter and time.monotonic() - self._page_written_at >= RELOAD_S):
                self._write_page()

    @contextmanager
    def waiting(self, phase: str, *, hint: str | None = None, interval_s: float = WAITING_INTERVAL_S) -> Iterator[None]:
        """Show ``phase`` and print a "still waiting" line every ``interval_s``.

        Use around a call that can block for minutes with no output of its
        own, such as connecting to a full training pool.
        """
        self("phase", name=phase)
        started = time.monotonic()
        done = threading.Event()

        def beat() -> None:
            while not done.wait(interval_s):
                self("waiting", phase=phase, waited_s=round(time.monotonic() - started), hint=hint)

        thread = threading.Thread(target=beat, name="progress-waiting", daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()

    def summary(self, result: Mapping[str, Any]) -> str:
        """One line: elapsed time, steps, final loss or reward, and evaluation accuracy."""
        elapsed = format_duration(time.monotonic() - self._started_at)
        line = f"✓ Done in {elapsed}"
        if result.get("steps") == 0:
            # Nothing trained (RL with no usable samples, say); a check mark would call it a success.
            line = f"✗ Finished in {elapsed} with no training steps"
        details = []
        if result.get("steps"):
            details.append(f"{result['steps']} training step" + ("" if result["steps"] == 1 else "s"))
        if self._last_loss is not None:
            details.append(f"final loss {self._last_loss:.4g}")
        if self._last_reward is not None:
            details.append(f"final reward {self._last_reward:.4g}")
        accuracies = self._accuracies()
        if len(accuracies) > 1:
            details.append(f"{self.accuracy_label} {accuracies[0]:.1%} → {accuracies[-1]:.1%}")
        elif accuracies:
            details.append(f"{self.accuracy_label} {accuracies[0]:.1%}")
        return line + (": " + ", ".join(details) if details else "")

    def print_summary(self, result: Mapping[str, Any], *, run_dir: str | Path | None = None) -> None:
        """Print the summary lines and record ``run_finished``."""
        line = self.summary(result)
        session = result.get("training_session") or self.session
        model = result.get("promoted_model") or self.model
        accuracies = self._accuracies()
        with self._lock:
            self._record(
                "run_finished",
                {
                    "duration_s": round(time.monotonic() - self._started_at, 1),
                    "steps": result.get("steps"),
                    "final_loss": self._last_loss,
                    "final_reward": self._last_reward,
                    "model": model,
                    # A run that was not promoted can still be sampled from this checkpoint for a while.
                    "sampler_checkpoint": result.get("sampler_checkpoint"),
                    "accuracy": accuracies[-1] if accuracies else None,
                    "session": session,
                    "cost": None,
                },
            )
            self._write_page()
        self.close()
        self._print(line)
        if model:
            self._print(f"  Model: {model}")
        if session:
            self._print(f"  Training session: {session}")
        run_dir = run_dir if run_dir is not None else self.run_dir
        if run_dir is not None:
            self._print(f"  Metrics and checkpoint paths: {run_dir}")
        if self.page_url is not None and self._recording:
            self._print_link("  Run page: ", self.page_url)

    def note(self, line: str) -> None:
        """Print a plain line above the status line (not recorded as an event)."""
        with self._lock:
            self.close_display()
            self._print(line)

    # Event handlers. Field names match the recipe's progress_fn calls.

    def _on_run_started(
        self,
        *,
        method: str = "rl",
        base_model: str | None = None,
        total_steps: int | None = None,
        run_id: str | None = None,
        stop_hint: str | None = None,
        **_: Any,
    ) -> None:
        self._method = method
        if total_steps:
            self._total_steps = total_steps
        what = method.upper() + (f" on {base_model.rsplit('/', 1)[-1]}" if base_model else "")
        steps = f", {total_steps} steps" if total_steps else ""
        self._print(f"Run {run_id}: {what}{steps}" if run_id else f"Starting {what}{steps}")
        if self.page_url is not None and self._recording:
            self._print_link("  Run page: ", self.page_url)
            if self._open_page and _can_open_browser():
                self._open_page = False
                self._write_page()  # the page must exist before the browser asks for it
                if _open_in_browser(self.page_url):
                    self._print("  Opened in your browser. It updates as training runs.")
        if stop_hint:
            self._print(f"  {stop_hint}")

    def _on_phase(self, *, name: str, **_: Any) -> None:
        self._phase = name

    def _on_waiting(self, *, phase: str, waited_s: float, hint: str | None = None, **_: Any) -> None:
        line = f"… Still {phase[:1].lower()}{phase[1:]} ({format_duration(waited_s)})"
        self._print(f"{line}. {hint}" if hint else line)

    def _on_session_starting(self, *, base_model: str, **_: Any) -> None:
        self._phase = f"Starting a serverless training session for {base_model.rsplit('/', 1)[-1]}"

    def _on_session_started(self, *, session: str | None, run: str | None, **_: Any) -> None:
        self.session, self.run = session, run
        if session:
            self._print(f"✓ Connected. Training session: {session}" + (f" (run {run})" if run else ""))
        else:
            self._print("✓ Connected to the training pool")
        self._phase = "Publishing the starting weights" if self._method == "rl" else "Preparing training"

    def _on_training_started(self, *, step: int, total_steps: int, **_: Any) -> None:
        # RL: rollouts for the first step start before its batch is handed over.
        self._step, self._total_steps = step, total_steps
        self._step_started_at = time.monotonic()
        self._phase = _SAMPLING if self._method == "rl" else _TRAINING

    def _on_step_started(self, *, step: int, total_steps: int, target_groups: int = 0, **_: Any) -> None:
        self._step, self._total_steps = step, total_steps
        self._groups_ready, self._groups_target = 0, target_groups
        self._phase = _SAMPLING if self._method == "rl" else _TRAINING

    def _on_rollout_finished(self, **_: Any) -> None:
        self._rollouts += 1

    def _on_groups_ready(self, *, count: int, **_: Any) -> None:
        self._groups_ready = count

    def _on_step_training(self, **_: Any) -> None:
        self._phase = _TRAINING

    def _on_step_waiting_for_evaluation(self, **_: Any) -> None:
        # The recipe joins an evaluation that may already be done.
        if self._evaluation_step is not None:
            self._phase = _WAITING

    def _on_sampler_publishing(self, **_: Any) -> None:
        self._phase = _PUBLISHING

    def _on_step_finished(
        self, *, step: int, total_steps: int, loss: float | None = None, reward: float | None = None, **_: Any
    ) -> None:
        elapsed = format_duration(time.monotonic() - self._step_started_at)
        line = f"✓ Step {step}/{total_steps} done in {elapsed}"
        if _is_number(loss):
            self._last_loss = float(loss)
            line += f" · loss {loss:.4g}"
        if _is_number(reward):
            self._last_reward = float(reward)
            line += f" · reward {reward:.4g}"
        self._print(line)
        self._step_started_at = time.monotonic()
        self._groups_ready = self._groups_target = self._rollouts = 0
        if step < total_steps:
            self._step = step + 1
            self._phase = _SAMPLING if self._method == "rl" else _TRAINING
        else:
            self._phase = ""

    def _on_checkpoint_saving(self, *, step: int, **_: Any) -> None:
        self._phase = f"Saving checkpoint (step {step})"

    def _on_checkpoint_saved(self, *, step: int, ref: str | None = None, **_: Any) -> None:
        if ref:
            # A resume (DCP) reference looks like a sampler path, but create_sampling_client cannot load it.
            self._print(f"✓ Saved a resumable checkpoint at step {step}: {ref} (resume only; cannot be sampled)")
        else:
            self._print(f"✓ Saved a checkpoint at step {step}")
        # The next step's time should not include the save.
        self._step_started_at = time.monotonic()
        self._phase = _TRAINING if self._method != "rl" and step < self._total_steps else ""

    def _on_evaluation_started(self, *, step: int, label: str | None = None, **_: Any) -> None:
        self._evaluation_step, self._evaluation_label = step, label
        self._evaluation_started_at = time.monotonic()
        self._evaluation_started_wall = time.time()
        self._evaluation_rollouts = 0
        if self._method != "rl":
            # SFT evaluates between phases, so the evaluation is the whole status.
            self._phase = ""

    def _on_evaluation_rollout_finished(self, **_: Any) -> None:
        self._evaluation_rollouts += 1

    def _on_evaluation_finished(
        self, *, step: int, metrics: Mapping[str, Any], label: str | None = None, **_: Any
    ) -> None:
        self.evaluations[step] = dict(metrics)
        label = _model_label(step, label)
        if metrics.get("eval/failed"):
            self._print(f"✗ Evaluation of the {label} failed; training continues")
        elif self.accuracy_metric in metrics:
            self._print(f"✓ {label[0].upper()}{label[1:]} {self.accuracy_label}: {metrics[self.accuracy_metric]:.1%}")
        elif _is_number(metrics.get("eval/loss")):
            self._print(f"✓ {label[0].upper()}{label[1:]} held-out loss: {metrics['eval/loss']:.4g}")
        else:
            elapsed = format_duration(time.monotonic() - self._evaluation_started_at)
            self._print(f"✓ Evaluated the {label} in {elapsed}")
        self._evaluation_step = self._evaluation_label = None

    def _on_promoting(self, *, model: str, **_: Any) -> None:
        self._print(f"Promoting the tuned adapter to model {model} so it can be deployed")
        self._phase = "Promoting the tuned adapter"

    def _on_promoted(self, *, model: str, **_: Any) -> None:
        self.model = model
        self._print(f"✓ Promoted: {model}")
        self._phase = ""

    def _on_error(
        self,
        *,
        message: str,
        hint: str | None = None,
        advice: str | None = None,
        detail: str | None = None,
        **_: Any,
    ) -> None:
        self._print(f"✗ {message}" + "".join(f" {text}" for text in (advice, hint) if text))
        if detail:
            self._print(f"  Details: {detail}")

    def _on_stopped(self, *, message: str | None = None, **_: Any) -> None:
        self.close_display()
        if message:
            self._print(message)
        self._phase = ""

    # Rendering.

    def close_display(self) -> None:
        """Stop the spinner but keep logging (before printing a multi-line message)."""
        with self._lock:
            if self._progress is not None:
                self._progress.stop()
                self._progress = None

    def _accuracies(self) -> list[float]:
        return [
            metrics[self.accuracy_metric]
            for _step, metrics in sorted(self.evaluations.items())
            if self.accuracy_metric in metrics and not metrics.get("eval/failed")
        ]

    def _status(self) -> str:
        parts = []
        step = f"Step {self._step}/{self._total_steps}"
        if self._phase == _SAMPLING:
            counts = f"{self._rollouts} done"
            if self._groups_target:
                counts += f", {self._groups_ready}/{self._groups_target} groups"
            parts.append(f"{step}: generating rollouts ({counts})")
        elif self._phase in _STEP_PHASES:
            parts.append(f"{step}: {self._phase}")
        elif self._phase:
            parts.append(self._phase)
        if self._evaluation_step is not None:
            label = f"Evaluating the {_model_label(self._evaluation_step, self._evaluation_label)}"
            # A loss evaluation reports no per-example progress, so show a count only when there is one.
            if self.evaluation_samples:
                label += f" ({self._evaluation_rollouts}/{self.evaluation_samples})"
            elif self._evaluation_rollouts:
                label += f" ({self._evaluation_rollouts})"
            parts.append(label)
        return " · ".join(parts) or "Finishing up"

    def _refresh(self, *, significant: bool, counter: bool = False) -> None:
        status = self._status()
        if not self._animate:
            # Counters print at most every so often, so a long evaluation is not silent in a log file.
            due = counter and time.monotonic() - self._last_printed_at >= _COUNTER_LINE_INTERVAL_S
            if (significant or due) and status != self._last_printed:
                self._last_printed = status
                self._last_printed_at = time.monotonic()
                elapsed = format_duration(time.monotonic() - self._started_at)
                self._print(f"[{elapsed}] {status}")
            return
        if self._progress is None:
            # Started on the first event so tokenizer download bars print first.
            # Only the text column shrinks, so the spinner and clock stay visible.
            self._progress = Progress(
                SpinnerColumn(),
                TextColumn(
                    "{task.description}",
                    markup=False,
                    table_column=Column(ratio=1, no_wrap=True, overflow="ellipsis"),
                ),
                TimeElapsedColumn(),
                console=self.console,
                transient=True,
                expand=True,
            )
            self._progress.start()
            self._task = self._progress.add_task(status, total=None)
        else:
            self._progress.update(self._task, description=status)

    def _print(self, line: str) -> None:
        self.console.print(line, markup=False, highlight=False, soft_wrap=True)

    def _print_link(self, label: str, uri: str) -> None:
        """Print ``uri`` underlined in cyan so terminals open it on Cmd-click.

        Terminals that support hyperlinks also get it as an embedded link.
        Without a terminal (or with ``NO_COLOR``) it prints as plain text.
        """
        link = Text(uri, style=Style(link=uri, underline=True, color="cyan"))
        self.console.print(Text.assemble((label, "bold"), link), highlight=False, soft_wrap=True)

    # Event log and run page.

    def _record(self, event: str, fields: Mapping[str, Any]) -> bool:
        """Append one event to progress.jsonl; return whether it was written."""
        if not self._recording or self.run_dir is None:
            return False
        row = {
            "t": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "elapsed_s": round(time.monotonic() - self._started_at, 1),
            "event": event,
            **{key: _jsonable(value) for key, value in fields.items()},
        }
        try:
            if self._log is None:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                # Line-buffered: every event reaches the file as it happens.
                self._log = (self.run_dir / PROGRESS_FILE).open("a", buffering=1)
            if event == "run_started":
                # Agents give the user the same link that the terminal prints.
                row["page_url"] = self.page_url
            self._log.write(json.dumps(row) + "\n")
            self._recorded.append(row)
        except OSError as exc:
            self._stop_recording(exc)
            return False
        return True

    def _live(self) -> dict[str, Any]:
        """What the status line shows, for the page, plus when the script last made progress."""
        evaluation = None
        if self._evaluation_step is not None:
            evaluation = {
                "name": _model_label(self._evaluation_step, self._evaluation_label),
                "done": self._evaluation_rollouts,
                "total": self.evaluation_samples,
                "started_at": self._evaluation_started_wall,
            }
        return {
            "status": self._status(),
            "evaluation": evaluation,
            "progress_at": self._progress_wall,
            "alive_at": time.time(),
            "heartbeat_s": HEARTBEAT_S,
        }

    def _write_page(self) -> None:
        if not self._recording or self.run_dir is None:
            return
        try:
            write_run_page(
                self.run_dir / RUN_PAGE_FILE,
                self._recorded,
                title=self.title,
                started_at=self._started_wall,
                live=self._live(),
            )
        except OSError as exc:
            self._stop_recording(exc)
            return
        self._page_written_at = time.monotonic()
        if self._heartbeat is None and not self._closed.is_set():
            self._heartbeat = threading.Thread(target=self._beat, name="run-page-heartbeat", daemon=True)
            self._heartbeat.start()

    def _beat(self) -> None:
        """Rewrite the page now and then, so it can tell a slow call from a script that has exited."""
        while not self._closed.wait(HEARTBEAT_S):
            with self._lock:
                if self._closed.is_set():
                    return
                self._write_page()

    def _stop_recording(self, exc: OSError) -> None:
        # A full disk or a read-only directory must not stop training.
        self._recording = False
        self._print(f"Progress log and run page are off: {exc}")


def safe_progress(progress_fn: ProgressFn | None) -> ProgressFn:
    """Wrap ``progress_fn`` so a display bug never stops a training run."""

    failed = False

    def notify(event: str, /, **fields: Any) -> None:
        nonlocal failed
        if progress_fn is None or failed:
            return
        try:
            progress_fn(event, **fields)
        except Exception:
            failed = True
            logger.warning("progress_fn failed on %r; progress reporting is off", event, exc_info=True)

    return notify


def session_and_run(service: Any, training_client: Any) -> tuple[str | None, str | None]:
    """The serverless training session and run names, when the clients have them."""
    session = getattr(service, "training_session_name", None) or getattr(service, "training_session_id", None)
    run = getattr(training_client, "run_name", None) or getattr(training_client, "run_id", None)
    return session, run


def progress_stop(progress: ProgressFn, exc: BaseException) -> None:
    """Record why the run stopped: Ctrl-C or a signal is a stop, anything else a failure."""
    # Recipes turn Ctrl-C and SIGTERM into TerminatedBySignal after their cleanup.
    if isinstance(exc, KeyboardInterrupt) or (isinstance(exc, TerminatedBySignal) and exc.signal_name == "SIGINT"):
        progress("stopped", reason="ctrl_c")
    elif isinstance(exc, TerminatedBySignal):
        progress("stopped", reason="signal", message=f"Stopped by {exc.signal_name}.")
    elif isinstance(exc, UserConfigError):
        # Cookbook-written text about the user's own setup or data; safe to show on the page.
        progress("error", kind="config", message=str(exc))
        progress("stopped", reason="error")
    else:
        # The error's own text goes to the page too; the traceback stays in the terminal.
        detail = _error_text(exc)
        progress(
            "error",
            kind="unexpected",
            message=f"The run failed ({error_label(exc)}).",
            hint="The full error follows.",
            advice=error_advice(exc),
            **({"detail": detail} if detail else {}),
        )
        progress("stopped", reason="error")


_ERROR_TEXT_LIMIT = 2000


def _error_text(exc: BaseException) -> str:
    """The exception's own message, capped; the type is already in the event's message."""
    text = str(exc).strip()
    return text if len(text) <= _ERROR_TEXT_LIMIT else text[: _ERROR_TEXT_LIMIT - 1] + "…"


def log_to_file(run_dir: str | Path, name: str = "train.log") -> Path:
    """Send the detailed log to ``run_dir/name``; the terminal keeps warnings and progress lines.

    The recipes' JSON metrics lines go to the same file. Hugging Face Hub
    messages go through these handlers too, so each prints once instead of
    also through the library's own handler.
    """
    path = Path(run_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter("%(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler, console], force=True)
    _drop_library_handler("huggingface_hub")
    send_metrics_json_to_log()
    return path


def _drop_library_handler(name: str) -> None:
    """Remove the stream handler a library adds to its own logger; its records still reach the root handlers."""
    try:
        importlib.import_module(name)
    except ImportError:
        return
    library_logger = logging.getLogger(name)
    for library_handler in list(library_logger.handlers):
        if type(library_handler) is logging.StreamHandler:
            library_logger.removeHandler(library_handler)


def run_with_progress(
    train: Callable[..., Mapping[str, Any]],
    config: Any,
    *,
    run_dir: str | Path,
    method: str,
    title: str,
    stop_hint: str | None = None,
    **progress_options: Any,
) -> Mapping[str, Any]:
    """Run ``train(config, progress_fn=...)`` with a :class:`TerminalProgress` in ``run_dir``.

    Prints the run's milestones and the run page link, opens the page,
    records a Ctrl-C, signal or failure as the run's last event, and prints the
    summary after a finished run.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with TerminalProgress(run_dir=run_dir, title=title, **progress_options) as progress:
        progress(
            "run_started",
            method=method,
            base_model=getattr(config, "base_model", None),
            run_id=run_dir.name,
            stop_hint=stop_hint,
        )
        try:
            result = train(config, progress_fn=progress)
        except BaseException as exc:
            progress_stop(progress, exc)
            raise
    progress.print_summary(result, run_dir=run_dir)
    return result


def _can_open_browser() -> bool:
    """Whether this looks like a desktop session where a browser tab can open."""
    if os.environ.get(OPEN_RUN_PAGE_ENV, "").strip().lower() in {"0", "false", "no", "off"}:
        return False
    if os.environ.get("CI") or os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    if sys.platform in ("darwin", "win32"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _open_in_browser(url: str) -> bool:
    """Ask the browser to open ``url``; return whether it accepted within a moment.

    Some launchers (a custom ``BROWSER`` command, for one) wait until the browser
    exits, so the request runs on a daemon thread and training goes on without it.
    Opening a tab is a convenience; it must never stop or delay a training run.
    """
    accepted: list[bool] = []

    def launch() -> None:
        try:
            accepted.append(bool(webbrowser.open(url)))
        except Exception:
            logger.debug("Could not open the run page in a browser", exc_info=True)

    thread = threading.Thread(target=launch, name="open-run-page", daemon=True)
    thread.start()
    thread.join(_BROWSER_LAUNCH_WAIT_S)
    return bool(accepted and accepted[0])


def error_label(exc: BaseException) -> str:
    """Name an error by HTTP status or type only.

    Used in fixed headlines. A run that fails unexpectedly records the error's
    own text separately, as the error event's ``detail``.
    """
    status = getattr(exc, "status_code", None)
    return f"HTTP {status}" if isinstance(status, int) else type(exc).__name__


def error_advice(exc: BaseException) -> str | None:
    """What to try next, from the error's HTTP status and error class; ``None`` when they say nothing.

    Never quotes the error's own text, which can carry upstream diagnostics.
    """
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        return None
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and body.get("error_class") == "capacity_exhausted":
        return "Fireworks has no training capacity for this model right now. Try again in a few minutes."
    if status == 401:
        return "The API key was not accepted. Check FIREWORKS_API_KEY."
    if status == 403:
        return "The account is not allowed to do this. Check that FIREWORKS_API_KEY belongs to the right account."
    if status == 404:
        return "Something the run asked for was not found. Check the model and account names."
    if status == 429:
        return "Fireworks is limiting requests for this account. Wait a few minutes and try again."
    if status >= 500:
        return "Fireworks had a server error. Try again in a few minutes."
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def _model_label(step: int, label: str | None = None) -> str:
    """The evaluated model as the terminal and page name it. Keep in step with ``modelName`` in run_page.py."""
    if step == 0:
        return "original model"
    return "trained model" if label == "tuned" else f"model after step {step}"
