from __future__ import annotations

import io
import json
import re
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

import training.utils.progress as progress_module
from rich.console import Console
from training.examples.tools import progress_demo
from training.utils.client import ReconnectableClient
from training.utils.progress import TerminalProgress, error_advice, error_label, format_duration
from training.utils.run_page import render_run_page


def _without_colors(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _run_events(progress: TerminalProgress) -> None:
    progress("session_starting", base_model="accounts/fireworks/models/muse-glimmer")
    progress("session_started", session="accounts/a/trainingSessions/ts-123", run="run-1")
    progress("evaluation_started", step=0)
    progress("step_started", step=1, total_steps=2, target_groups=4)
    for _ in range(3):
        progress("rollout_finished")
        progress("evaluation_rollout_finished", step=0)
    progress("groups_ready", step=1, count=4)
    progress("step_training", step=1)
    progress("step_waiting_for_evaluation", step=1)
    progress("evaluation_finished", step=0, metrics={"eval/accuracy": 0.297, "eval/failed": 0.0})
    progress("sampler_publishing", step=1)
    progress("step_finished", step=1, total_steps=2)
    progress("evaluation_started", step=1)
    progress("evaluation_finished", step=1, metrics={"eval/failed": 1.0})
    progress("checkpoint_saving", step=2)
    progress("evaluation_started", step=2)
    progress("evaluation_finished", step=2, metrics={"eval/accuracy": 0.359, "eval/failed": 0.0})
    progress("some_future_event", anything=1)


def test_without_a_terminal_prints_one_line_per_phase_and_no_counters() -> None:
    out = io.StringIO()
    with TerminalProgress(
        evaluation_samples=64,
        accuracy_metric="eval/accuracy",
        console=Console(file=out, force_terminal=False, width=40),
    ) as progress:
        _run_events(progress)
    progress.print_summary({"steps": 2}, run_dir="./run")

    # Counters (rollouts, groups, eval samples) never print a line of their own.
    assert out.getvalue().splitlines() == [
        "[0s] Starting a serverless training session for muse-glimmer",
        "✓ Connected. Training session: accounts/a/trainingSessions/ts-123 (run run-1)",
        "[0s] Publishing the starting weights · Evaluating the original model (0/64)",
        "[0s] Step 1/2: generating rollouts (0 done, 0/4 groups) · Evaluating the original model (0/64)",
        "[0s] Step 1/2: training · Evaluating the original model (3/64)",
        "[0s] Step 1/2: waiting for evaluation · Evaluating the original model (3/64)",
        "✓ Original model accuracy: 29.7%",
        "[0s] Step 1/2: publishing new weights",
        "✓ Step 1/2 done in 0s",
        "[0s] Step 2/2: generating rollouts (0 done) · Evaluating the model after step 1 (0/64)",
        "✗ Evaluation of the model after step 1 failed; training continues",
        "[0s] Saving checkpoint (step 2)",
        "[0s] Saving checkpoint (step 2) · Evaluating the model after step 2 (0/64)",
        "✓ Model after step 2 accuracy: 35.9%",
        "✓ Done in 0s: 2 training steps, accuracy 29.7% → 35.9%",
        "  Training session: accounts/a/trainingSessions/ts-123",
        "  Metrics and checkpoint paths: ./run",
    ]


def test_terminal_animates_then_keeps_only_milestones(monkeypatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    out = io.StringIO()
    progress = TerminalProgress(
        accuracy_metric="eval/accuracy",
        console=Console(file=out, force_terminal=True, width=120),
    )
    with progress:
        _run_events(progress)
        assert progress._progress is not None
    assert progress._progress is None
    text = out.getvalue()
    assert "Training session: accounts/a/trainingSessions/ts-123" in text
    assert "Model after step 2 accuracy: 35.9%" in text
    assert "accuracy 29.7% → 35.9%" in progress.summary({"steps": 2})


def test_summary_without_evaluations() -> None:
    progress = TerminalProgress(console=Console(file=io.StringIO(), force_terminal=False))
    assert progress.summary({"steps": 3}) == "✓ Done in 0s: 3 training steps"
    assert progress.summary({"steps": 0}) == "✗ Finished in 0s with no training steps"


def test_format_duration() -> None:
    assert format_duration(42.9) == "42s"
    assert format_duration(451) == "7m 31s"
    assert format_duration(3 * 3600 + 5 * 60) == "3h 05m"


def _quiet_console() -> Console:
    return Console(file=io.StringIO(), force_terminal=False, width=200)


def _events(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_run_dir_writes_each_event_to_disk_as_it_happens(tmp_path) -> None:
    progress = TerminalProgress(run_dir=tmp_path, console=_quiet_console())
    progress("run_started", method="sft", base_model="accounts/fireworks/models/m", total_steps=2, run_id="r1")
    progress("rollout_finished")
    progress("step_finished", step=1, total_steps=2, loss=float("nan"), grad_norm=0.5)
    # Readable while the run is still going, not only after close.
    rows = _events(tmp_path / "progress.jsonl")
    assert [row["event"] for row in rows] == ["run_started", "step_finished"]
    assert rows[1]["loss"] is None and rows[1]["grad_norm"] == 0.5
    assert {"t", "elapsed_s"} <= rows[0].keys()
    page = (tmp_path / "run.html").read_text()
    assert '"finished": false' in page and '"total_steps": 2' in page
    progress.print_summary({"steps": 2})
    rows = _events(tmp_path / "progress.jsonl")
    assert rows[-1]["event"] == "run_finished" and rows[-1]["steps"] == 2 and rows[-1]["cost"] is None
    assert '"finished": true' in (tmp_path / "run.html").read_text()


def test_sft_steps_print_loss_and_the_summary_names_the_model(tmp_path) -> None:
    out = io.StringIO()
    progress = TerminalProgress(
        accuracy_metric="eval/exact_match",
        accuracy_label="exact match",
        run_dir=tmp_path,
        console=Console(file=out, force_terminal=False, width=200),
    )
    progress("run_started", method="sft", base_model="accounts/fireworks/models/m", total_steps=2, run_id="r1")
    progress("session_started", session="s1", run=None)
    progress("evaluation_started", step=0)
    progress("evaluation_finished", step=0, metrics={"eval/exact_match": 0.25})
    progress("training_started", step=1, total_steps=2)
    progress("step_finished", step=1, total_steps=2, loss=1.23456)
    progress("checkpoint_saved", step=1, ref="acme/run-1/starter-step-1")
    progress("step_finished", step=2, total_steps=2, loss=0.5)
    progress("evaluation_started", step=2)
    progress("evaluation_finished", step=2, metrics={"eval/exact_match": 0.75})
    progress("promoting", model="accounts/acme/models/x")
    progress("promoted", model="accounts/acme/models/x")
    progress.print_summary({"steps": 2})
    lines = out.getvalue().splitlines()
    assert "[0s] Step 1/2: training" in lines
    assert "✓ Step 1/2 done in 0s · loss 1.235" in lines
    # The reference resumes training only, so the line says it cannot be sampled.
    saved = "✓ Saved a resumable checkpoint at step 1: acme/run-1/starter-step-1 (resume only; cannot be sampled)"
    assert saved in lines
    assert "✓ Original model exact match: 25.0%" in lines
    # Promotion is announced before it happens.
    assert lines.index("Promoting the tuned adapter to model accounts/acme/models/x so it can be deployed") < lines.index(
        "✓ Promoted: accounts/acme/models/x"
    )
    assert "✓ Done in 0s: 2 training steps, final loss 0.5, exact match 25.0% → 75.0%" in lines
    assert "  Model: accounts/acme/models/x" in lines
    assert _events(tmp_path / "progress.jsonl")[-1]["model"] == "accounts/acme/models/x"


def test_rl_steps_print_reward() -> None:
    out = io.StringIO()
    progress = TerminalProgress(console=Console(file=out, force_terminal=False, width=200))
    progress("step_finished", step=1, total_steps=3, reward=0.4375, grad_norm=0.2)
    assert "✓ Step 1/3 done in 0s · reward 0.4375" in out.getvalue()
    assert progress.summary({"steps": 1}) == "✓ Done in 0s: 1 training step, final reward 0.4375"


def test_a_save_without_a_resume_reference_is_not_labeled_resume_only() -> None:
    # A sampler-only save reports no reference; only a DCP reference is resume-only.
    out = io.StringIO()
    progress = TerminalProgress(console=Console(file=out, force_terminal=False, width=200))
    progress("checkpoint_saved", step=3)
    assert out.getvalue().splitlines() == ["✓ Saved a checkpoint at step 3"]


def test_waiting_prints_a_line_while_a_call_blocks(tmp_path) -> None:
    out = io.StringIO()
    progress = TerminalProgress(run_dir=tmp_path, console=Console(file=out, force_terminal=False, width=200))
    with progress.waiting("Connecting to the training pool", hint="Ctrl-C stops it.", interval_s=0.05):
        time.sleep(0.2)
    assert "… Still connecting to the training pool (0s). Ctrl-C stops it." in out.getvalue()
    waits = [row for row in _events(tmp_path / "progress.jsonl") if row["event"] == "waiting"]
    assert waits and waits[0]["phase"] == "Connecting to the training pool"


def test_errors_and_stops_print_plain_lines(tmp_path) -> None:
    out = io.StringIO()
    progress = TerminalProgress(run_dir=tmp_path, console=Console(file=out, force_terminal=False, width=200))
    progress("error", kind="run_limit", message="Serverless training limit reached.", detail="HTTP 429")
    progress("stopped", reason="error", step=0, message="The run stopped after step 0.")
    assert out.getvalue().splitlines() == [
        "✗ Serverless training limit reached.",
        "  Details: HTTP 429",
        "The run stopped after step 0.",
    ]
    assert '"finished": true' in (tmp_path / "run.html").read_text()


def test_an_unwritable_run_dir_turns_logging_off_without_stopping(tmp_path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    out = io.StringIO()
    progress = TerminalProgress(run_dir=blocker / "run", console=Console(file=out, force_terminal=False, width=200))
    progress("step_finished", step=1, total_steps=1, loss=0.1)
    progress("step_finished", step=1, total_steps=1, loss=0.1)
    assert out.getvalue().count("Progress log and run page are off") == 1


def test_run_page_embeds_events_safely() -> None:
    page = render_run_page(
        [{"t": "x", "elapsed_s": 0, "event": "error", "message": "</script><b>"}, {"t": "x", "event": "x", "m": "</ScRiPt>"}],
        title="a<b",
    )
    data = page.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert "<" not in data and "\\u003c/ScRiPt" in data
    assert json.loads(data)["events"][0]["message"] == "</script><b>"
    assert "<title>a&lt;b</title>" in page


def test_error_label_never_includes_the_server_message() -> None:
    class Upstream(Exception):
        status_code = 503
        message = "private upstream diagnostic"

    assert error_label(Upstream()) == "HTTP 503"
    assert error_label(RuntimeError("secret")) == "RuntimeError"


def test_one_file_link_at_the_start_and_the_end(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    run_dir = tmp_path / "a run"
    out = io.StringIO()
    progress = TerminalProgress(run_dir=run_dir, console=Console(file=out, force_terminal=True, width=300))
    progress("run_started", method="sft", run_id="r1")
    progress.print_summary({"steps": 0})
    uri = (run_dir / "run.html").resolve().as_uri()
    assert progress.page_url == uri and "%20" in uri
    text = _without_colors(out.getvalue())
    # The same clickable link (an OSC 8 hyperlink around the visible URL), printed twice.
    assert text.count(f"{uri}\x1b]8;;") == 2 and text.count("Run page: ") == 2
    assert "http://" not in text and "Event log" not in text
    # Agents read the same link from the log.
    assert _events(run_dir / "progress.jsonl")[0]["page_url"] == uri


def test_the_page_opens_in_the_browser_once_on_a_desktop(tmp_path, monkeypatch) -> None:
    opened = []

    def fake_open(url):
        # The page is on disk before the browser asks for it.
        assert Path(urllib.request.url2pathname(url.removeprefix("file://"))).is_file()
        opened.append(url)
        return True

    monkeypatch.setattr(progress_module.webbrowser, "open", fake_open)
    monkeypatch.setattr(progress_module.sys, "platform", "darwin")
    for name in ("FIREWORKS_OPEN_RUN_PAGE", "CI", "SSH_CONNECTION", "SSH_TTY"):
        monkeypatch.delenv(name, raising=False)
    out = io.StringIO()
    progress = TerminalProgress(run_dir=tmp_path, console=Console(file=out, width=300))
    progress("run_started", method="sft", run_id="r1")
    progress("run_started", method="sft", run_id="r1")
    progress.close()
    assert opened == [progress.page_url]
    assert out.getvalue().count("Opened in your browser.") == 1


@pytest.mark.parametrize(
    ("env", "platform"),
    [
        ({"FIREWORKS_OPEN_RUN_PAGE": "0"}, "darwin"),
        ({"CI": "true"}, "darwin"),
        ({"SSH_CONNECTION": "10.0.0.1 22 10.0.0.2 22"}, "darwin"),
        ({}, "linux"),  # no display
    ],
)
def test_the_page_does_not_open_without_a_desktop(tmp_path, monkeypatch, env, platform) -> None:
    opened = []
    monkeypatch.setattr(progress_module.webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.setattr(progress_module.sys, "platform", platform)
    for name in ("FIREWORKS_OPEN_RUN_PAGE", "CI", "SSH_CONNECTION", "SSH_TTY", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    out = io.StringIO()
    progress = TerminalProgress(run_dir=tmp_path, console=Console(file=out, width=300))
    progress("run_started", method="sft", run_id="r1")
    progress.close()
    assert opened == [] and "Opened in your browser" not in out.getvalue()
    assert "Run page: " in out.getvalue()


def test_a_browser_error_does_not_stop_the_run(tmp_path, monkeypatch) -> None:
    def broken_open(url):
        raise RuntimeError("no browser")

    monkeypatch.setattr(progress_module.webbrowser, "open", broken_open)
    monkeypatch.setattr(progress_module, "_can_open_browser", lambda: True)
    out = io.StringIO()
    progress = TerminalProgress(run_dir=tmp_path, console=Console(file=out, width=300))
    progress("run_started", method="sft", run_id="r1")
    progress.close()
    assert "Run page: " in out.getvalue() and "Opened in your browser" not in out.getvalue()


def test_a_browser_that_never_returns_does_not_hold_up_training(tmp_path, monkeypatch) -> None:
    release = threading.Event()
    monkeypatch.setattr(progress_module.webbrowser, "open", lambda url: release.wait(30))
    monkeypatch.setattr(progress_module, "_can_open_browser", lambda: True)
    monkeypatch.setattr(progress_module, "_BROWSER_LAUNCH_WAIT_S", 0.2)
    out = io.StringIO()
    progress = TerminalProgress(run_dir=tmp_path, console=Console(file=out, width=300))
    started = time.monotonic()
    try:
        progress("run_started", method="sft", run_id="r1")
        progress("step_finished", step=1, total_steps=1, loss=0.5)
        assert time.monotonic() - started < 2
        assert "Run page: " in out.getvalue() and "Opened in your browser" not in out.getvalue()
    finally:
        release.set()
        progress.close()


def test_the_page_reloads_from_disk_until_the_run_is_over() -> None:
    running = render_run_page([{"event": "run_started", "t": "2026-01-01T00:00:00+00:00"}])
    assert "location.reload()" in running and "fetch(" not in running
    # A long run keeps training_started, which the training bar needs, past 200 newer events.
    long_run = [{"event": "run_started"}, {"event": "training_started", "step": 1, "total_steps": 90}]
    long_run += [{"event": "phase", "name": f"Publishing step {i}"} for i in range(250)]
    assert '"event": "training_started"' in render_run_page(long_run)
    finished = render_run_page([{"event": "run_started"}, {"event": "run_finished", "steps": 1}])
    assert '"finished": true' in finished
    assert 'label = untrained ? "Finished without training"' in finished


def test_the_demo_replays_a_run_and_its_failure(tmp_path) -> None:
    assert progress_demo.main(["--run-dir", str(tmp_path / "ok"), "--steps", "5", "--step-seconds", "0"]) == 0
    events = [row["event"] for row in _events(tmp_path / "ok" / "progress.jsonl")]
    assert events[0] == "run_started" and "checkpoint_saved" in events and events[-1] == "run_finished"
    assert progress_demo.main(["--run-dir", str(tmp_path / "bad"), "--step-seconds", "0", "--fail-at-step", "2"]) == 1
    assert _events(tmp_path / "bad" / "progress.jsonl")[-1]["reason"] == "error"


def test_without_a_terminal_counts_print_now_and_then(monkeypatch) -> None:
    monkeypatch.setattr(progress_module, "_COUNTER_LINE_INTERVAL_S", 0.0)
    out = io.StringIO()
    progress = TerminalProgress(evaluation_samples=3, console=Console(file=out, force_terminal=False, width=200))
    progress("evaluation_started", step=0)
    progress("evaluation_rollout_finished", step=0)
    progress("evaluation_rollout_finished", step=0)
    assert "[0s] Evaluating the original model (2/3)" in out.getvalue().splitlines()


def test_a_loss_evaluation_shows_no_example_count() -> None:
    out = io.StringIO()
    progress = TerminalProgress(console=Console(file=out, force_terminal=False, width=200))
    progress("run_started", method="sft", total_steps=2)
    progress("evaluation_started", step=0)
    assert "[0s] Evaluating the original model" in out.getvalue().splitlines()


def _fake_sft(steps: int, *, fail: BaseException | None = None):
    def train(config, *, progress_fn):
        progress_fn("session_started", session="ts-1", run="run-1")
        progress_fn("training_started", step=1, total_steps=steps)
        for step in range(1, steps + 1):
            progress_fn("step_finished", step=step, total_steps=steps, loss=1.0 / step)
        if fail is not None:
            raise fail
        return {"steps": steps}

    return train


def test_run_with_progress_records_a_finished_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = type("Config", (), {"base_model": "accounts/fireworks/models/glm-5p3-flash"})()
    result = progress_module.run_with_progress(
        _fake_sft(2), config, run_dir=tmp_path / "run-a", method="sft", title="SFT"
    )
    assert result == {"steps": 2}
    events = _events(tmp_path / "run-a" / "progress.jsonl")
    assert events[0]["event"] == "run_started" and events[0]["base_model"].endswith("glm-5p3-flash")
    assert events[-1]["event"] == "run_finished" and events[-1]["final_loss"] == 0.5
    assert (tmp_path / "run-a" / "run.html").exists()


@pytest.mark.parametrize(
    ("failure", "reason"), [(KeyboardInterrupt(), "ctrl_c"), (RuntimeError("boom"), "error")]
)
def test_run_with_progress_records_why_a_run_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: BaseException, reason: str
) -> None:
    with pytest.raises(type(failure)):
        progress_module.run_with_progress(
            _fake_sft(1, fail=failure), object(), run_dir=tmp_path, method="sft", title="SFT"
        )
    events = _events(tmp_path / "progress.jsonl")
    assert events[-1]["event"] == "stopped" and events[-1]["reason"] == reason


def test_held_out_loss_prints_without_an_accuracy_metric(tmp_path: Path) -> None:
    out = io.StringIO()
    progress = TerminalProgress(console=Console(file=out, width=200), run_dir=tmp_path)
    with progress:
        progress("evaluation_started", step=0)
        progress("evaluation_finished", step=0, metrics={"eval/loss": 0.4321})
    assert "Original model held-out loss: 0.4321" in out.getvalue()


def test_session_and_run_reads_the_run_id_through_the_client_wrapper() -> None:
    client = ReconnectableClient.from_training_client(
        SimpleNamespace(run_id="run-1"), base_model="accounts/fireworks/models/m", job_id="ts-1"
    )
    service = SimpleNamespace(training_session_id="ts-1")
    assert progress_module.session_and_run(service, client) == ("ts-1", "run-1")


def test_log_to_file_keeps_json_metrics_off_the_terminal(tmp_path, capsys, monkeypatch):
    import logging

    import training.utils.logging as logging_utils

    monkeypatch.setattr(logging_utils, "_metrics_json_to_log", False)
    logging_utils.log_metrics_json(1, ce_loss=0.5)
    assert json.loads(capsys.readouterr().out) == {"type": "metrics", "step": 1, "ce_loss": 0.5}

    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    try:
        path = progress_module.log_to_file(tmp_path)
        logging_utils.log_metrics_json(2, ce_loss=0.25)
        for handler in root.handlers:
            handler.flush()
        captured = capsys.readouterr()
        assert '"type": "metrics"' not in captured.out + captured.err
        assert '{"type": "metrics", "step": 2, "ce_loss": 0.25}' in path.read_text()
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)


def test_links_are_underlined_on_a_terminal_and_plain_otherwise(tmp_path):
    styled = io.StringIO()
    TerminalProgress(console=Console(file=styled, force_terminal=True, color_system="standard"))._print_link(
        "  Run page: ", "file:///tmp/x/run.html"
    )
    assert "\x1b[4" in styled.getvalue() or ";4m" in styled.getvalue()
    plain = io.StringIO()
    TerminalProgress(console=Console(file=plain, force_terminal=False))._print_link(
        "  Run page: ", "file:///tmp/x/run.html"
    )
    assert plain.getvalue() == "  Run page: file:///tmp/x/run.html\n"


def test_status_after_connecting_says_training_is_being_prepared():
    progress = TerminalProgress(console=Console(file=io.StringIO(), force_terminal=False))
    progress("run_started", method="sft", base_model="accounts/fireworks/models/m")
    progress("session_started", session="accounts/a/trainingSessions/ts-1", run="run-1")
    assert progress._status() == "Preparing training"
    progress("training_started", step=1, total_steps=3)
    assert progress._status() == "Step 1/3: training"


def test_log_to_file_prints_hugging_face_notices_once(tmp_path):
    import logging

    pytest.importorskip("huggingface_hub")
    hub = logging.getLogger("huggingface_hub")
    root = logging.getLogger()
    saved_handlers, saved_level, saved_hub = root.handlers[:], root.level, hub.handlers[:]
    hub.addHandler(logging.StreamHandler())
    try:
        path = progress_module.log_to_file(tmp_path)
        assert not [h for h in hub.handlers if type(h) is logging.StreamHandler]
        logging.getLogger("huggingface_hub.utils._http").warning("Warning: set a HF_TOKEN")
        for handler in root.handlers:
            handler.flush()
        assert "Warning: set a HF_TOKEN" in path.read_text()
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
        hub.handlers[:] = saved_hub


def test_render_workers_do_not_repeat_hugging_face_notices(monkeypatch):
    import logging
    import os

    from training.utils import streaming

    monkeypatch.delenv("HF_HUB_VERBOSITY", raising=False)
    hub = logging.getLogger("huggingface_hub")
    monkeypatch.setattr(hub, "level", logging.WARNING)
    seen = []
    streaming._init_render_worker_process(None, seen.append, 3)
    assert seen == [3]
    assert os.environ["HF_HUB_VERBOSITY"] == "error" and hub.level == logging.ERROR


def _page_data(path: Path) -> dict:
    page = path.read_text()
    return json.loads(page.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0])


def test_the_page_shows_evaluation_counts_the_event_log_leaves_out(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(progress_module, "RELOAD_S", 0.0)
    progress = TerminalProgress(evaluation_samples=4, run_dir=tmp_path, console=_quiet_console())
    progress("run_started", method="sft", total_steps=2, run_id="r1")
    progress("evaluation_started", step=0, label="base")
    progress("evaluation_rollout_finished", step=0)
    progress("evaluation_rollout_finished", step=0)
    live = _page_data(tmp_path / "run.html")["live"]
    assert live["evaluation"]["name"] == "original model"
    assert (live["evaluation"]["done"], live["evaluation"]["total"]) == (2, 4)
    assert live["status"] == "Evaluating the original model (2/4)"
    assert live["alive_at"] >= live["progress_at"] > 0
    assert [row["event"] for row in _events(tmp_path / "progress.jsonl")] == ["run_started", "evaluation_started"]
    progress.close()


def test_the_finished_model_is_called_the_trained_model(tmp_path) -> None:
    out = io.StringIO()
    progress = TerminalProgress(
        accuracy_metric="eval/exact_match",
        accuracy_label="exact match",
        console=Console(file=out, force_terminal=False, width=200),
    )
    progress("evaluation_started", step=13, label="tuned")
    progress("evaluation_finished", step=13, label="tuned", metrics={"eval/exact_match": 0.82})
    assert "[0s] Evaluating the trained model" in out.getvalue().splitlines()
    assert "✓ Trained model exact match: 82.0%" in out.getvalue().splitlines()


def test_the_page_hears_from_a_running_script_without_new_events(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(progress_module, "HEARTBEAT_S", 0.05)
    progress = TerminalProgress(run_dir=tmp_path, console=_quiet_console())
    progress("run_started", method="sft", total_steps=2, run_id="r1")
    first = _page_data(tmp_path / "run.html")["live"]["alive_at"]
    deadline = time.monotonic() + 5
    while _page_data(tmp_path / "run.html")["live"]["alive_at"] == first and time.monotonic() < deadline:
        time.sleep(0.02)
    live = _page_data(tmp_path / "run.html")["live"]
    assert live["alive_at"] > first and live["progress_at"] <= first
    # Waiting on the pool keeps the page fresh without counting as progress.
    progress("waiting", phase="Connecting to the training pool", waited_s=600, hint=None)
    waited = _page_data(tmp_path / "run.html")
    assert waited["events"][-1]["event"] == "waiting" and waited["live"]["progress_at"] <= first
    progress.close()
    time.sleep(0.1)
    closed = (tmp_path / "run.html").read_text()
    time.sleep(0.2)
    assert (tmp_path / "run.html").read_text() == closed  # the heartbeat ends with the run


def test_error_advice_names_a_next_step_from_the_status_and_error_class() -> None:
    def failure(status: int) -> Exception:
        exc = Exception("private upstream diagnostic")
        exc.status_code = status  # type: ignore[attr-defined]
        return exc

    assert "FIREWORKS_API_KEY" in error_advice(failure(401))
    assert "right account" in error_advice(failure(403))
    assert "Wait a few minutes" in error_advice(failure(429))
    assert "server error" in error_advice(failure(503))
    capacity = failure(409)
    capacity.body = {"detail": "private upstream diagnostic", "error_class": "capacity_exhausted"}  # type: ignore[attr-defined]
    assert error_advice(capacity) == "Fireworks has no training capacity for this model right now. Try again in a few minutes."
    assert error_advice(failure(409)) is None
    assert error_advice(failure(400)) is None and error_advice(RuntimeError("x")) is None
    assert all("private" not in (error_advice(failure(s)) or "") for s in (401, 403, 404, 429, 500))


def test_an_unexpected_failure_records_advice_for_the_page(tmp_path) -> None:
    class Upstream(Exception):
        status_code = 429

    progress = TerminalProgress(run_dir=tmp_path, console=_quiet_console())
    progress_module.progress_stop(progress, Upstream("slow down"))
    error = _events(tmp_path / "progress.jsonl")[0]
    assert error["message"] == "The run failed (HTTP 429)." and "Wait a few minutes" in error["advice"]
    progress.close()
