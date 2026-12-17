"""A self-contained HTML page that shows a training run as it happens.

:class:`training.utils.progress.TerminalProgress` rewrites the page after each
event. The events are embedded in the file, so a browser opens it straight
from disk, during the run and after it. While the run is going the page reloads
itself every few seconds; it stops once the run finishes, stops, or fails. If
the script writes nothing for a few minutes, the page says so. It reads the
same rows as ``progress.jsonl``.

Its layout follows a design by the Fireworks design team: a card for what the
run is doing now, with a progress bar and a sign of life; a card with the
trained model's ID and a before-and-after evaluation table once it is done;
and the resume command, with a Copy button, when a run stops early.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

__all__ = ["RELOAD_S", "render_run_page", "write_run_page"]

# Seconds between page updates while the run is going.
RELOAD_S = 5
# Other events kept on the page; these once-per-run and step rows are always kept.
# ``training_started`` drives the training bar, so a long run must not lose it.
_RECENT_EVENTS = 200
_KEEP_ALWAYS = frozenset(
    {"run_started", "session_started", "training_started", "step_finished", "evaluation_finished", "promoted"}
)
_TERMINAL_EVENTS = frozenset({"run_finished", "stopped"})


def _page_events(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    other = [i for i, row in enumerate(events) if row.get("event") not in _KEEP_ALWAYS]
    keep = set(other[-_RECENT_EVENTS:])
    return [row for i, row in enumerate(events) if i in keep or row.get("event") in _KEEP_ALWAYS]


def render_run_page(
    events: Sequence[dict[str, Any]],
    *,
    title: str | None = None,
    status: str | None = None,
    started_at: float | None = None,
    live: dict[str, Any] | None = None,
) -> str:
    """Return the page HTML.

    ``live`` is what the script is doing now: ``status`` (the terminal's status
    line), ``evaluation`` (name, done, total, started_at), ``progress_at`` and
    ``alive_at`` (Unix times of the last progress and of this write), and
    ``heartbeat_s``. ``status`` alone is the older form of it. ``started_at`` is
    the run's start as a Unix time; with it the page's elapsed time counts up
    every second between updates.
    """
    finished = bool(events) and events[-1].get("event") in _TERMINAL_EVENTS
    if live is None and status is not None:
        live = {"status": status}
    data = {
        "title": title,
        "finished": finished,
        "started_at": started_at,
        "live": live,
        "events": _page_events(events),
    }
    heading = (title or "Training run").replace("&", "&amp;").replace("<", "&lt;")
    # Escaped so no text in the data, such as a run ID, can end the script element.
    embedded = json.dumps(data).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _TEMPLATE.replace("__TITLE__", heading).replace("__DATA__", embedded)


def write_run_page(
    path: str | Path,
    events: Sequence[dict[str, Any]],
    *,
    title: str | None = None,
    status: str | None = None,
    started_at: float | None = None,
    live: dict[str, Any] | None = None,
) -> None:
    """Write the page atomically, so a reload never shows half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    page = render_run_page(events, title=title, status=status, started_at=started_at, live=live)
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, path)


# The Fireworks mark (the glyph without the wordmark).
_GLYPH = (
    "M81.7059 54.1818 C78.5142 54.6039 55.4095 56.7847 55.4095 56.7847 C55.4095 56.7847 73.5555 "
    "41.8118 75.8594 40.0496 L72.5652 32.0864 L53.2692 51.3455 C47.3171 57.2857 49.3284 62.1476 "
    "57.7376 62.1466 L85 62.1447 L81.7059 54.1818 Z M12.4348 32.0864 L9.1406 40.0496 C11.4445 41.8118 "
    "29.5906 56.7847 29.5906 56.7847 C29.5906 56.7847 6.4858 54.6039 3.2942 54.1818 L0 62.1447 "
    "L27.2625 62.1466 C35.6717 62.1476 37.683 57.2857 31.7308 51.3455 L12.4348 32.0864 Z M58.7645 "
    "22.8534 L48.3445 48.046 C45.1308 55.8169 39.8694 55.8169 36.6556 48.046 L26.2356 22.8534 "
    "L34.8532 22.8534 C35.6009 25.6561 42.5 48.1476 42.5 48.1476 C42.5 48.1476 49.3169 25.9641 50.147 "
    "22.8534 L58.7645 22.8534 Z"
)

_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%27-4 14 93 57%27%3E%3Cpath fill=%27%23280016%27 d=%27__GLYPH_URL__%27/%3E%3C/svg%3E">
<style>
/* Fireworks brand colors and fonts, from case-studies/common/fireworks-brand.css. Nothing is fetched. */
:root{--bg:#f9f7f5;--card:#fff;--tile:#f1ece7;--ink:#280016;--muted:#706666;--line:#e2ddd8;--accent:#a71e7e;--track:#ece4ea;--ok:#148a15;--okbg:#eaf6ea;--bad:#e51d1d;--badbg:#fdeceb;--warn:#c14e07;--warnbg:#fdf1e6;
--sans:'ABC Monument Grotesk','Monument Grotesk',Inter,ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif;
--serif:'Sharp Serif Text','Crimson Text',ui-serif,Georgia,serif;--mono:'ABC Monument Grotesk Mono','Favorit Mono',ui-monospace,SFMono-Regular,Menlo,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#121212;--card:#1a1a1a;--tile:#222222;--ink:#f5f5f5;--muted:#a3a3a3;--line:#2e2e2e;--accent:#f776c7;--track:#333333;--ok:#36f237;--okbg:#173a1c;--bad:#ff6666;--badbg:#4a1420;--warn:#ffb56b;--warnbg:#45200f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 var(--sans);-webkit-font-smoothing:antialiased}
main{max-width:980px;margin:0 auto;padding:20px 16px 48px}
.brand{display:flex;align-items:center;gap:8px;margin:0 0 22px;padding-bottom:12px;border-bottom:1px solid var(--line);color:var(--ink)}
.brand svg{width:auto;height:18px}.brand span{font:500 11px/1 var(--mono);letter-spacing:.06em;text-transform:uppercase}
h1{font:600 26px/1.2 var(--sans);letter-spacing:-.02em;margin:0 0 12px}
.pill{display:inline-block;padding:2px 10px;border-radius:96px;font:600 12px/1.5 var(--sans);letter-spacing:0;margin-left:10px;vertical-align:middle;border:1px solid currentColor}
.running{color:var(--accent)}.finished{color:var(--ok)}.stopped{color:var(--warn)}.failed{color:var(--bad)}.stale{color:var(--warn)}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:2px 24px;margin:0 0 18px;font-size:13px}
.meta div{display:flex;gap:12px;min-width:0}.meta dt{color:var(--muted);width:84px;flex:none}.meta dd{margin:0;overflow-wrap:anywhere}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:14px}
.tile{background:var(--tile);border-radius:12px;padding:12px 14px}
.label{color:var(--muted);font:500 11px/1.4 var(--sans)}.value{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;margin-bottom:14px}
.row+.row{margin-top:14px}.rowhead{display:flex;justify-content:space-between;gap:12px;font-weight:600}.count{font-variant-numeric:tabular-nums}
.bar{height:6px;border-radius:6px;background:var(--track);margin:8px 0 4px;overflow:hidden}.bar span{display:block;height:100%;background:var(--accent);border-radius:6px}
.note{color:var(--muted);font-size:13px}.pulse{color:var(--muted);font-size:13px;margin-top:10px;display:flex;align-items:center;gap:6px}
.pulse.warn{color:var(--warn)}.dot{width:8px;height:8px;border-radius:50%;background:var(--accent);animation:beat 1.6s ease-in-out infinite}
@keyframes beat{50%{opacity:.25}}@media (prefers-reduced-motion:reduce){.dot{animation:none}}
.notice{border-radius:12px;padding:12px 14px;margin-bottom:14px;background:var(--badbg);border:1px solid var(--bad);white-space:pre-wrap}
.notice.warn{background:var(--warnbg);border-color:var(--warn)}.detail{font:12px/1.45 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0 0}.small{font-size:12px;margin-top:6px}.muted{color:var(--muted)}
.code,.modelbox{display:flex;align-items:center;justify-content:space-between;gap:12px;border-radius:10px;padding:10px 12px;margin-top:10px;white-space:normal}
.code{background:var(--card);border:1px solid var(--line)}.modelbox{background:var(--okbg)}
code{font:13px/1.45 var(--mono);overflow-wrap:anywhere}
.copy{flex:none;font:500 13px var(--sans);color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:8px;padding:5px 12px;cursor:pointer}.copy:hover{border-color:var(--ink)}
.donehead{font-size:16px;font-weight:600}.donehead .ok{color:var(--ok)}
table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:7px 8px;border-top:1px solid var(--line);vertical-align:top;text-align:left}
th{color:var(--muted);font-weight:500;border-top:none;font-size:12px}.result{margin-top:12px}.result td:not(:first-child),.result th:not(:first-child){text-align:right;font-variant-numeric:tabular-nums}.result .strong{font-weight:600}
td.t{color:var(--muted);white-space:nowrap;font-variant-numeric:tabular-nums;width:70px}td.info{color:var(--muted);text-align:right;overflow-wrap:anywhere}tr.err td{color:var(--bad)}
.events tr:first-child td{border-top:none}details summary{cursor:pointer;color:var(--muted);font-size:13px;margin-top:8px}
.chart{position:relative}.legend{color:var(--muted);font-size:12px;margin-top:2px}.key{display:inline-block;vertical-align:middle;margin:0 5px 0 12px}.key:first-child{margin-left:0}.key.line{width:14px;height:2px;background:var(--accent)}.key.open{width:9px;height:9px;border:2px solid var(--ink);border-radius:50%}.chart .empty{position:absolute;inset:28px 0 28px;display:grid;place-items:center;color:var(--muted)}.card svg{width:100%;height:240px;display:block}svg text{fill:var(--muted);font-size:11px}
h2{font:600 15px/1.3 var(--sans);margin:0 0 6px}footer{color:var(--muted);font-size:12px;margin-top:20px}footer a{color:inherit}
</style></head>
<body><main><div class="brand"><svg viewBox="0 22 85 41" role="img" aria-label="Fireworks"><path fill="currentColor" d="__GLYPH__"/></svg><span>Fireworks Training</span></div><div id="app"></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const RELOAD_MS = __RELOAD_S__ * 1000, app = document.getElementById("app");
// With no progress for this long, the page warns, even though the script is still running.
const STALL_S = 300;
const METHODS = {sft: "Supervised fine-tuning (SFT)", rl: "Reinforcement learning (RL)", dpo: "Direct preference optimization (DPO)"};
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const dur = s => { s = Math.round(s || 0); if (s < 60) return s + "s"; const m = Math.floor(s / 60);
  return m < 60 ? m + "m " + String(s % 60).padStart(2, "0") + "s" : Math.floor(m / 60) + "h " + String(m % 60).padStart(2, "0") + "m"; };
// Whole units for "12m ago" and "No progress for 12m".
const brief = s => s < 60 ? Math.max(0, Math.round(s)) + "s" : s < 3600 ? Math.floor(s / 60) + "m" : dur(s);
const ago = s => s < 5 ? "just now" : brief(s) + " ago";
// Rounded, since it is an estimate: "about 40s", "about 26 min", "about 2h 10m".
const roughly = t => "about " + (t < 55 ? Math.max(10, Math.round(t / 10) * 10) + "s" : t < 3570 ? Math.round(t / 60) + " min" : dur(Math.round(t / 600) * 600));
const num = v => typeof v !== "number" ? "–" : Number.isInteger(v) ? String(v) : Math.abs(v) >= 100 ? v.toFixed(0) : String(+v.toPrecision(4));
const short = name => String(name || "").split("/").pop();
// Keep in step with _model_label in progress.py.
const modelName = e => e.step === 0 ? "original model" : e.label === "tuned" ? "trained model" : "model after step " + e.step;
const copyBox = (cls, label, text) => `<div class="${cls}"><div>${label ? `<div class="label">${esc(label)}</div>` : ""}<code>${esc(text)}</code></div><button class="copy" type="button" data-copy="${esc(text)}">Copy</button></div>`;
function render(D) {
const E = D.events, L = D.live || {}, last = name => [...E].reverse().find(e => e.event === name);
const start = last("run_started") || {}, steps = E.filter(e => e.event === "step_finished");
const fin = last("run_finished"), stop = last("stopped"), err = last("error"), end = E[E.length - 1] || {};
const over = !!(fin || stop), now = Date.now() / 1000;
// While it runs, the script rewrites this page at least every heartbeat_s, so an old write means
// it is no longer running. Without a heartbeat, the last event's time stands in.
const lastEventAt = end.t ? Date.parse(end.t) / 1000 : now;
const aliveAge = now - (L.alive_at || lastEventAt), progressAge = now - (L.progress_at || lastEventAt);
let status = "running", label = "Running";
// A run can finish without training, e.g. RL that found no usable samples; don't call that done.
const untrained = !!fin && fin.steps === 0;
if (fin) { status = untrained ? "stopped" : "finished"; label = untrained ? "Finished without training" : "Finished"; }
else if (stop) { status = stop.reason === "error" ? "failed" : "stopped"; label = status === "failed" ? "Failed" : "Stopped"; }
else if (aliveAge > (L.heartbeat_s ? 3 * L.heartbeat_s : 180)) { status = "stale"; label = "No update for " + brief(aliveAge); }
// Before the first step, the method decides: RL reports reward, SFT and DPO report loss.
const metric = steps.some(s => typeof s.loss === "number") ? "loss"
  : steps.some(s => typeof s.reward === "number") || start.method === "rl" ? "reward" : "loss";
const lastStep = steps[steps.length - 1] || {}, done = lastStep.step || 0;
const total = lastStep.total_steps || (last("training_started") || {}).total_steps || start.total_steps;
const evals = E.filter(e => e.event === "evaluation_finished");
let html = `<h1>${esc(D.title || start.run_id || "Training run")}<span class="pill ${status}">${esc(label)}</span></h1>`;
const meta = [["Method", METHODS[start.method] || String(start.method || "").toUpperCase()], ["Run", start.run_id],
  ["Base model", short(start.base_model)], ["Session", short((last("session_started") || {}).session)]].filter(([, v]) => v);
html += `<dl class="meta">${meta.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>`;

// Why the run ended early, and what to do about it. The page shows the error's text; only the
// terminal has the traceback.
if (err) html += `<div class="notice"><b>${esc(err.message)}</b>${err.advice ? " " + esc(err.advice) : ""}${
  err.kind !== "unexpected" && err.hint ? " " + esc(err.hint) : ""}${err.detail ? `<div class="detail">${esc(err.detail)}</div>` : ""}${
  err.kind === "unexpected" ? `<div class="small muted">The full traceback is in the terminal where the run started.</div>` : ""}</div>`;
if (stop) {
  const cmd = stop.resume_command, text = cmd ? String(stop.message || "").split("\\n")[0] : stop.message
    || (stop.reason === "error" ? "" : "Stopped" + (stop.step != null ? ` after step ${stop.step}${total ? " of " + total : ""}` : "") + ".");
  if (text || cmd) html += `<div class="notice warn">${esc(text)}${cmd ? copyBox("code", "", cmd) : ""}</div>`;
}
if (untrained) html += `<div class="notice warn">No training steps ran, so the model did not change.${
  start.method === "rl" ? " In RL, this happens when no group of samples could be used, for example when every sample of a prompt got the same reward." : ""}</div>`;
if (status === "stale") html += `<div class="notice warn">This page has not heard from the training script for ${brief(aliveAge)}. If the script was closed or the computer went to sleep, training stopped${
  done ? " after step " + done : ""}.${L.status ? " Its last status was: " + esc(L.status) + "." : ""}</div>`;

// What the script is doing now, as bars when there is a count.
const rows = [];
let leftLabel = "", left = "";
const ev = !over && L.evaluation;
if (ev) {
  const t = ev.total, d = ev.done || 0;
  rows.push({title: "Evaluating the " + ev.name, count: t ? d + " / " + t : d ? String(d) : "", frac: t ? d / t : null,
    note: t && start.method !== "rl" ? `Checking its answers on ${t} examples held out from training.` : ""});
  if (t) { leftLabel = "Evaluation left"; left = d > 0 && ev.started_at ? roughly((now - ev.started_at) / d * (t - d)) : "estimating…"; }
}
if (!over && last("training_started") && total && done < total) {
  // The status line, without the evaluation part shown above and without repeating "training".
  const phase = String(L.status || "").split(" · Evaluating")[0];
  rows.push({title: "Training", count: done + " / " + total + " steps", frac: done / total,
    note: phase && phase !== `Step ${done + 1}/${total}: training` ? phase : ""});
  if (!leftLabel) {
    // From the pace of the last few steps (they include checkpoint and evaluation pauses). It leaves
    // out promotion and the final evaluation, so it says "about".
    const recent = steps.slice(-6), a = recent[0], b = recent[recent.length - 1];
    leftLabel = "Training left";
    left = recent.length < 2 || b.step <= a.step ? "estimating…" : roughly((total - done) * (b.elapsed_s - a.elapsed_s) / (b.step - a.step));
  }
}
if (!over && !rows.length) rows.push({title: L.status || "Starting"});

const stepText = fin ? String(fin.steps ?? done) : done + (total ? " / " + total : "");
// Counts up every second while the run is live; frozen once it is over or has gone quiet.
ticking = !over && status !== "stale" && typeof D.started_at === "number";
// Once the script has gone quiet, elapsed time stops where the script was last heard from.
const quietAt = status === "stale" && L.alive_at && typeof D.started_at === "number" ? L.alive_at - D.started_at : end.elapsed_s;
const tiles = [["Step", stepText], [metric === "loss" ? "Loss" : "Reward", num(lastStep[metric])],
  ["Elapsed", ticking ? liveElapsed() : dur(fin ? fin.duration_s : quietAt)]];
// An estimate from the recent pace means nothing once progress has stopped.
if (status === "running" && progressAge < STALL_S && leftLabel) tiles.push([leftLabel, left]);
html += `<div class="tiles">${tiles.map(([k, v]) => `<div class="tile"><div class="label">${esc(k)}</div><div class="value"${
  k === "Elapsed" ? ' id="elapsed"' : ""}>${esc(v)}</div></div>`).join("")}</div>`;

if (!over) {
  let card = rows.map(r => `<div class="row"><div class="rowhead"><span>${esc(r.title)}</span>${r.count ? `<span class="count">${esc(r.count)}</span>` : ""}</div>${
    r.frac != null ? `<div class="bar"><span style="width:${(Math.min(1, Math.max(0, r.frac)) * 100).toFixed(1)}%"></span></div>` : ""}${
    r.note ? `<div class="note">${esc(r.note)}</div>` : ""}</div>`).join("");
  if (status === "running") card += progressAge >= STALL_S
    ? `<div class="pulse warn">⚠ No progress for ${brief(progressAge)}. The script is still running and waiting on Fireworks.</div>`
    : `<div class="pulse"><span class="dot"></span>Still working · updated ${ago(progressAge)}</div>`;
  html += `<div class="card">${card}</div>`;
}

// Before and after: the first evaluation (the original model) and the last one.
const M = e => e.metrics || {}, good = evals.filter(e => !M(e)["eval/failed"]);
const cols = good.length > 1 ? [good[0], good[good.length - 1]] : good.slice(0, 1);
const has = key => cols.some(e => typeof M(e)[key] === "number");
const accKey = ["eval/accuracy", "eval/exact_match"].find(has);
const pct = v => +(v * 100).toFixed(1) + "%";
const correct = e => { const v = M(e)[accKey], n = M(e)["eval/examples"];
  return typeof v !== "number" ? "–" : n ? Math.round(v * n) + " / " + n : v >= 0 && v <= 1 ? pct(v) : num(v); };
const resultRows = [];
if (accKey) resultRows.push([accKey === "eval/exact_match" ? "Correct (exact match)" : "Correct", correct]);
if (has("eval/mean_answer_tokens")) resultRows.push(["Answer length",
  e => typeof M(e)["eval/mean_answer_tokens"] === "number" ? "~" + Math.round(M(e)["eval/mean_answer_tokens"]) + " tokens" : "–"]);
if (has("eval/loss")) resultRows.push(["Held-out loss", e => num(M(e)["eval/loss"])]);
const heading = e => e.step === 0 ? "Before" : e.label === "tuned" ? "After" : "After step " + e.step;
const n = cols.length && M(cols[0])["eval/examples"];
const result = resultRows.length ? `<table class="result"><tr><th>${n ? `Evaluation on ${n} held-out examples` : "Held-out evaluation"}</th>${
  cols.map(e => `<th>${esc(heading(e))}</th>`).join("")}</tr>${resultRows.map(([name, f]) => `<tr><td>${esc(name)}</td>${
  cols.map((e, i) => `<td${cols.length > 1 && i === cols.length - 1 ? ' class="strong"' : ""}>${esc(f(e))}</td>`).join("")}</tr>`).join("")}</table>` : "";
if (fin) html += `<div class="card"><div class="donehead">${untrained ? `Ended after ${esc(dur(fin.duration_s))}` : `Done in ${esc(dur(fin.duration_s))} <span class="ok">✓</span>`}</div>${
  fin.model ? copyBox("modelbox", "Trained model", fin.model)
  : fin.sampler_checkpoint ? copyBox("modelbox", "Trained adapter, for create_sampling_client (kept about 30 days)", fin.sampler_checkpoint) : ""}${result}</div>`;
else if (result) html += `<div class="card">${result}</div>`;

const pts = steps.filter(s => typeof s[metric] === "number").map(s => [s.step, s[metric]]);
// Draws one chart. Each series is a line through its points or open dots; the x axis covers the
// steps so far, like most training dashboards (progress against the plan is in the Step tile).
// Dots are zero-length round strokes, so they stay round when the chart stretches to the page.
const chart = (title, series, legend, empty, isPct, yRange) => {
  const W = 940, H = 240, Lm = 48, R = 12, T = 12, B = 28;
  const all = series.flatMap(s => s.pts), xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const x0 = xs.length ? Math.min(...xs) : 1, x1 = Math.max(...xs, x0 + 1);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (yRange) [y0, y1] = yRange;
  if (!(y1 > y0)) { const pad = Math.abs(y0) * 0.1 || 1; y0 -= pad; y1 += pad; }
  const X = x => Lm + (x - x0) / (x1 - x0) * (W - Lm - R), Y = y => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  const fmt = v => isPct ? pct(v) : num(v);
  const dot = (p, color, width) => `<path d="M${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}h0" stroke="${color}" stroke-width="${width}" stroke-linecap="round" vector-effect="non-scaling-stroke"/>`;
  const marks = series.map(s => s.open
    ? s.pts.map(p => dot(p, s.color, 10) + dot(p, "var(--card)", 5)).join("")
    : (s.pts.length > 1 ? `<polyline points="${s.pts.map(p => X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(" ")}" fill="none" stroke="${s.color}" stroke-width="2" vector-effect="non-scaling-stroke"/>` : "")
      + (s.pts.length < 80 ? s.pts.map(p => dot(p, s.color, 5)).join("") : "")).join("");
  const xsUniq = new Set(xs).size;
  return `<div class="card chart"><h2>${esc(title)}</h2>${legend ? `<div class="legend">${legend}</div>` : ""}${
    all.length ? "" : `<div class="empty">${esc(empty)}</div>`}<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <line x1="${Lm}" y1="${H - B}" x2="${W - R}" y2="${H - B}" stroke="var(--line)"/>
    ${all.length > 1 ? `<text x="4" y="${T + 10}">${fmt(y1)}</text><text x="4" y="${H - B}">${fmt(y0)}</text>` : ""}
    ${all.length ? `<text x="${Lm}" y="${H - 8}">step ${x0}</text>` : ""}${xsUniq > 1 ? `<text x="${W - R}" y="${H - 8}" text-anchor="end">step ${x1}</text>` : ""}
    ${marks}</svg></div>`;
};
// Held-out evaluations go on the chart too: an eval loss next to the training loss shows
// overfitting (training loss falls while eval loss rises). Accuracy gets its own chart.
const evalPts = key => evals.filter(e => typeof M(e)[key] === "number").map(e => [e.step, M(e)[key]]);
const evalLoss = metric === "loss" ? evalPts("eval/loss") : [];
const legend = evalLoss.length ? `<span class="key line"></span>Training loss <span class="key open"></span>Eval loss (held-out data)` : "";
// The chart is on the page from the start, so people know it is coming.
html += chart(metric === "loss" ? "Training loss" : "Reward",
  [{pts, color: "var(--accent)"}, {pts: evalLoss, color: "var(--ink)", open: true}], legend,
  over ? "No steps finished." : "Waiting for the first step.");
// With 3 or more evaluations, accuracy gets a chart on a fixed 0-100% axis, so the size of a change
// reads honestly. With fewer, a line would invent a trend; the table above has them.
const accPts = accKey ? evalPts(accKey) : [], accPct = accPts.every(p => p[1] >= 0 && p[1] <= 1);
if (accPts.length >= 3) html += chart((accKey === "eval/exact_match" ? "Exact match" : "Accuracy") + " on held-out data (step 0 is the original model)",
  [{pts: accPts, color: "var(--ink)"}], "", "", accPct, accPct ? [0, 1] : null);

// Recent events, newest first, in words.
const correctText = e => { const k = ["eval/accuracy", "eval/exact_match"].find(k => typeof M(e)[k] === "number");
  return k ? (M(e)["eval/examples"] ? Math.round(M(e)[k] * M(e)["eval/examples"]) + " / " + M(e)["eval/examples"] + " correct" : pct(M(e)[k]))
    : typeof M(e)["eval/loss"] === "number" ? "held-out loss " + num(M(e)["eval/loss"]) : ""; };
const skip = new Set(["t", "elapsed_s", "event"]);
const describe = e => Object.entries(e).filter(([k, v]) => !skip.has(k) && v !== null && typeof v !== "object")
  .map(([k, v]) => k + "=" + (typeof v === "number" ? num(v) : v)).join("  ");
const told = e => { switch (e.event) {
  case "run_started": return ["Started", e.total_steps ? e.total_steps + " steps planned" : ""];
  case "session_starting": return ["Connecting to the training pool", ""];
  case "waiting": return ["Still " + String(e.phase || "waiting").replace(/^./, c => c.toLowerCase()), brief(e.waited_s)];
  case "session_started": return ["Connected", short(e.session)];
  case "phase": return [e.name, ""];
  case "training_started": return ["Training started", ""];
  case "step_started": return ["Step " + e.step + " started", ""];
  case "step_finished": return ["Step " + e.step + (e.total_steps ? " of " + e.total_steps : "") + " done",
    typeof e.loss === "number" ? "loss " + num(e.loss) : typeof e.reward === "number" ? "reward " + num(e.reward) : ""];
  case "checkpoint_saving": return ["Saving a checkpoint", "step " + e.step];
  case "checkpoint_saved": return ["Checkpoint saved", "step " + e.step];
  case "evaluation_started": return ["Evaluating the " + modelName(e), ""];
  case "evaluation_finished": return M(e)["eval/failed"] ? ["Evaluation of the " + modelName(e) + " failed", ""] : ["Evaluated the " + modelName(e), correctText(e)];
  case "promoting": return ["Saving the trained model", short(e.model)];
  case "promoted": return ["Trained model saved", short(e.model)];
  case "error": return [e.message, e.advice || ""];
  case "stopped": return [e.reason === "error" ? "Failed" : "Stopped", e.step != null ? "after step " + e.step : ""];
  case "run_finished": return ["Finished", short(e.model)];
  default: return [e.event, describe(e)];
} };
const items = [...E].reverse(), SHOWN = 8;
const eventRow = e => { const [what, info] = told(e);
  return `<tr class="${e.event === "error" ? "err" : ""}"><td class="t">${dur(e.elapsed_s)}</td><td>${esc(what)}</td><td class="info">${esc(info)}</td></tr>`; };
html += `<div class="card"><h2>Recent events</h2><table class="events">${items.slice(0, SHOWN).map(eventRow).join("")}</table>${
  items.length > SHOWN ? `<details data-keep="events"><summary>Show all ${items.length}</summary><table class="events">${items.slice(SHOWN).map(eventRow).join("")}</table></details>` : ""}${
  evals.length ? `<details data-keep="metrics"><summary>All evaluation metrics</summary><table>${evals.map(e => `<tr><td>${esc(modelName(e))}</td><td>${
    esc(Object.entries(M(e)).filter(([, v]) => typeof v === "number").map(([k, v]) => k + " " + num(v)).join(" · "))}</td></tr>`).join("")}</table></details>` : ""}</div>`;
html += `<footer>${over ? "This run is over; the page no longer updates." : "You can close this page; the run keeps going. It updates every __RELOAD_S__ seconds."} Every event is in the <a href="progress.jsonl">event log</a> (progress.jsonl, next to this page).</footer>`;
app.innerHTML = html;
// The page reloads every few seconds; keep opened sections open.
app.querySelectorAll("details[data-keep]").forEach(d => {
  const key = "run-page:" + d.dataset.keep;
  try { d.open = sessionStorage.getItem(key) === "1"; } catch (_) {}
  d.addEventListener("toggle", () => { try { sessionStorage.setItem(key, d.open ? "1" : "0"); } catch (_) {} });
});
}
function copyText(button) {
  const text = button.dataset.copy, copied = () => { button.textContent = "Copied"; setTimeout(() => { button.textContent = "Copy"; }, 1500); };
  // The Clipboard API can be missing or refused on a file:// page; select-and-copy works there.
  const fallback = () => { const area = document.createElement("textarea"); area.value = text; document.body.appendChild(area);
    area.select(); document.execCommand("copy"); area.remove(); copied(); };
  if (navigator.clipboard) navigator.clipboard.writeText(text).then(copied, fallback); else fallback();
}
document.addEventListener("click", e => { const button = e.target.closest("[data-copy]"); if (button) copyText(button); });
const D = JSON.parse(document.getElementById("data").textContent);
let ticking = false;
const liveElapsed = () => dur(Date.now() / 1000 - D.started_at);
render(D);
setInterval(() => { const el = document.getElementById("elapsed"); if (ticking && el) el.textContent = liveElapsed(); }, 1000);
// The script rewrites this file after each event; reload to pick up the latest.
if (!D.finished) setTimeout(() => location.reload(), RELOAD_MS);
</script></body></html>
""".replace("__RELOAD_S__", str(RELOAD_S)).replace("__GLYPH_URL__", _GLYPH.replace(" ", "%20")).replace("__GLYPH__", _GLYPH)
