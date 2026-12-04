"""A self-contained HTML page that shows a training run as it happens.

:class:`training.utils.progress.TerminalProgress` rewrites the page after each
event. The events are embedded in the file, so a browser can open it straight
from disk. While the script runs it also serves the page on a local address
(:mod:`training.utils.run_server`); there the page fetches itself every few
seconds and redraws in place, and if the script goes away it keeps the last
update and says so. Opened from disk it reloads instead. Either way it stops
once the run finishes, stops, or fails. It reads the same rows as
``progress.jsonl``.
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
# Other events kept on the page; step and evaluation rows are always kept.
_RECENT_EVENTS = 200
_KEEP_ALWAYS = frozenset({"run_started", "session_started", "step_finished", "evaluation_finished", "promoted"})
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
) -> str:
    """Return the page HTML.

    ``status`` is the current status line, shown as "Now". ``started_at`` is the
    run's start as a Unix time; with it the page's elapsed time counts up every
    second between updates.
    """
    finished = bool(events) and events[-1].get("event") in _TERMINAL_EVENTS
    data = {
        "title": title,
        "status": status,
        "finished": finished,
        "started_at": started_at,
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
) -> None:
    """Write the page atomically, so a reload never shows half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(render_run_page(events, title=title, status=status, started_at=started_at), encoding="utf-8")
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
:root{--bg:#f9f7f5;--card:#fff;--ink:#280016;--muted:#706666;--line:#e2ddd8;--accent:#a71e7e;--ok:#148a15;--bad:#e51d1d;--warn:#c14e07;
--sans:'ABC Monument Grotesk','Monument Grotesk',Inter,ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif;
--serif:'Sharp Serif Text','Crimson Text',ui-serif,Georgia,serif;--mono:'ABC Monument Grotesk Mono','Favorit Mono',ui-monospace,SFMono-Regular,Menlo,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#280016;--card:#330b21;--ink:#f9f7f5;--muted:#bdb6af;--line:#4d0f31;--accent:#f776c7;--ok:#36f237;--bad:#ff6666;--warn:#ffb56b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 var(--sans);-webkit-font-smoothing:antialiased}
main{max-width:980px;margin:0 auto;padding:20px 16px 48px}
.brand{display:flex;align-items:center;gap:8px;margin:0 0 18px;padding-bottom:12px;border-bottom:1px solid var(--line);color:var(--ink)}
.brand svg{width:auto;height:18px}.brand span{font:500 11px/1 var(--mono);letter-spacing:.06em;text-transform:uppercase}
h1{font:400 26px/1.2 var(--serif);letter-spacing:-.02em;margin:0 0 4px}.sub{color:var(--muted);margin:0 0 16px;word-break:break-all}
.pill{display:inline-block;padding:2px 10px;border-radius:96px;font:600 12px/1.5 var(--sans);letter-spacing:0;margin-left:10px;vertical-align:middle;border:1px solid currentColor}
.running{color:var(--accent)}.finished{color:var(--ok)}.stopped,.failed{color:var(--bad)}.stale{color:var(--warn)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.label{color:var(--muted);font:500 11px/1.4 var(--mono);letter-spacing:.04em;text-transform:uppercase}.value.small{font-size:13px;font-weight:500}.value{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums;word-break:break-word}
.notice{border-left:3px solid var(--bad);padding:8px 12px;margin-bottom:16px;background:var(--card);border-radius:6px}
.notice.warn{border-color:var(--warn)}
.chart{position:relative}.legend{color:var(--muted);font-size:12px;margin-top:2px}.key{display:inline-block;vertical-align:middle;margin:0 5px 0 12px}.key:first-child{margin-left:0}.key.line{width:14px;height:2px;background:var(--accent)}.key.open{width:9px;height:9px;border:2px solid var(--ink);border-radius:50%}.chart .empty{position:absolute;inset:28px 0 28px;display:grid;place-items:center;color:var(--muted)}.card svg{width:100%;height:240px;display:block}svg text{fill:var(--muted);font-size:11px}
table{width:100%;border-collapse:collapse;font-size:13px}td{padding:4px 8px;border-top:1px solid var(--line);vertical-align:top}
td.t{color:var(--muted);white-space:nowrap;font-variant-numeric:tabular-nums}tr.err td{color:var(--bad)}
h2{font:400 18px/1.3 var(--serif);margin:24px 0 8px}footer{color:var(--muted);font-size:12px;margin-top:24px}footer a{color:inherit}
</style></head>
<body><main><div class="brand"><svg viewBox="0 22 85 41" role="img" aria-label="Fireworks"><path fill="currentColor" d="__GLYPH__"/></svg><span>Fireworks Training</span></div><div id="app"></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const RELOAD_MS = __RELOAD_S__ * 1000, app = document.getElementById("app");
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const dur = s => { s = Math.round(s || 0); if (s < 60) return s + "s"; const m = Math.floor(s / 60);
  return m < 60 ? m + "m " + String(s % 60).padStart(2, "0") + "s" : Math.floor(m / 60) + "h " + String(m % 60).padStart(2, "0") + "m"; };
const num = v => typeof v !== "number" ? "–" : Number.isInteger(v) ? String(v) : Math.abs(v) >= 100 ? v.toFixed(0) : String(+v.toPrecision(4));
function render(D, lost) {
const E = D.events, last = name => [...E].reverse().find(e => e.event === name);
const start = last("run_started") || {}, steps = E.filter(e => e.event === "step_finished");
const fin = last("run_finished"), stop = last("stopped"), err = last("error"), end = E[E.length - 1] || {};
const ageS = end.t ? (Date.now() - Date.parse(end.t)) / 1000 : 0;
let status = "running", label = "Running";
if (fin) { status = "finished"; label = "Finished"; }
else if (stop) { status = stop.reason === "error" ? "failed" : "stopped"; label = status === "failed" ? "Failed" : "Stopped"; }
else if (lost) { status = "stale"; label = "Lost contact"; }
else if (ageS > 180) { status = "stale"; label = "No update for " + dur(ageS); }
// Before the first step, the method decides: RL reports reward, SFT and DPO report loss.
const metric = steps.some(s => typeof s.loss === "number") ? "loss"
  : steps.some(s => typeof s.reward === "number") || start.method === "rl" ? "reward" : "loss";
const lastStep = steps[steps.length - 1] || {};
const total = lastStep.total_steps || (last("training_started") || {}).total_steps || start.total_steps;
const evals = E.filter(e => e.event === "evaluation_finished");
let html = `<h1>${esc(D.title || start.run_id || "Training run")}<span class="pill ${status}">${esc(label)}</span></h1>`;
html += `<p class="sub">${esc([start.method && start.method.toUpperCase(), start.base_model].filter(Boolean).join(" · "))}${
  last("session_started")?.session ? " · session " + esc(last("session_started").session) : ""}</p>`;
if (err) html += `<div class="notice"><b>${esc(err.message)}</b> ${esc(err.hint || "")}${err.detail ? "<br><small>" + esc(err.detail) + "</small>" : ""}</div>`;
if (stop && stop.message) html += `<div class="notice warn"><pre style="white-space:pre-wrap;margin:0">${esc(stop.message)}</pre></div>`;
if (lost && status === "stale") html += `<div class="notice warn">Lost contact with the training script, so this page stopped updating. This is the last update it received. Check the terminal.</div>`;
else if (status === "stale") html += `<div class="notice warn">The script has not written an event for ${dur(ageS)}. It may still be waiting on the trainer, or it may have stopped. Check the terminal.</div>`;
// A finished run shows the steps it ran; the planned total is only an estimate.
const stepText = fin ? String(fin.steps ?? lastStep.step ?? 0) : (lastStep.step || 0) + (total ? " / " + total : "");
// Counts up every second while the run is live; frozen once it is over or out of contact.
ticking = !fin && !stop && !lost && typeof D.started_at === "number";
const cards = [["Step", stepText],
  [metric === "loss" ? "Loss" : "Reward", num(lastStep[metric])], ["Elapsed", ticking ? liveElapsed() : dur(fin ? fin.duration_s : end.elapsed_s)]];
// Time left in training, from the pace of the last few steps (they include checkpoint and
// evaluation pauses). It leaves out promotion and the final evaluation, so it says "about".
if (!fin && !stop && total) {
  const recentSteps = steps.slice(-6), a = recentSteps[0], b = recentSteps[recentSteps.length - 1];
  const left = total - (lastStep.step || 0);
  // Rounded, since it is an estimate: "about 40s", "about 26 min", "about 2h 10m".
  const roughly = t => t < 55 ? Math.max(10, Math.round(t / 10) * 10) + "s" : t < 3570 ? Math.round(t / 60) + " min" : dur(Math.round(t / 600) * 600);
  cards.push(["Training time left", left <= 0 ? "finishing up" : recentSteps.length < 2 || b.step <= a.step ? "estimating…"
    : "about " + roughly(left * (b.elapsed_s - a.elapsed_s) / (b.step - a.step))]);
}
// Held-out accuracy: with fewer than 3 evaluations (the starter checks only before and after
// training) a line would invent a trend, so it is a before-and-after card instead of a chart.
const evalPts = key => evals.filter(e => typeof (e.metrics || {})[key] === "number").map(e => [e.step, e.metrics[key]]);
const accKey = ["eval/accuracy", "eval/exact_match"].find(k => evalPts(k).length);
const accPts = accKey ? evalPts(accKey) : [], accName = accKey ? "Held-out " + accKey.replace("eval/", "").replace("_", " ") : "";
const accPct = accPts.every(p => p[1] >= 0 && p[1] <= 1), accFmt = v => accPct ? +(v * 100).toFixed(1) + "%" : num(v);
if (accPts.length && accPts.length < 3) {
  const [a0, a1] = [accPts[0], accPts[accPts.length - 1]];
  cards.push([accName, accPts.length === 2 ? accFmt(a0[1]) + " → " + accFmt(a1[1])
    : (a0[0] === 0 ? "base model " : "after step " + a0[0] + ": ") + accFmt(a0[1])]);
}
if (!fin && !stop && D.status) cards.push(["Now", D.status]);
if (fin && fin.model) cards.push(["Model", fin.model]);
if (fin && fin.cost != null) cards.push(["Cost", fin.cost]);
html += `<div class="grid">${cards.map(([k, v]) => `<div class="card"><div class="label">${esc(k)}</div><div class="value${String(v).length > 24 ? " small" : ""}"${k === "Elapsed" ? ' id="elapsed"' : ""}>${esc(v)}</div></div>`).join("")}</div>`;
const pts = steps.filter(s => typeof s[metric] === "number").map(s => [s.step, s[metric]]);
// Draws one chart. Each series is a line through its points or open dots; the x axis covers the
// steps so far, like most training dashboards (progress against the plan is in the Step card).
// Dots are zero-length round strokes, so they stay round when the chart stretches to the page.
const chart = (title, series, legend, empty, pct, yRange) => {
  const W = 940, H = 240, L = 48, R = 12, T = 12, B = 28;
  const all = series.flatMap(s => s.pts), xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const x0 = xs.length ? Math.min(...xs) : 1, x1 = Math.max(...xs, x0 + 1);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (yRange) [y0, y1] = yRange;
  if (!(y1 > y0)) { const pad = Math.abs(y0) * 0.1 || 1; y0 -= pad; y1 += pad; }
  const X = x => L + (x - x0) / (x1 - x0) * (W - L - R), Y = y => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  const fmt = v => pct ? +(v * 100).toFixed(1) + "%" : num(v);
  const dot = (p, color, width) => `<path d="M${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}h0" stroke="${color}" stroke-width="${width}" stroke-linecap="round" vector-effect="non-scaling-stroke"/>`;
  const marks = series.map(s => s.open
    ? s.pts.map(p => dot(p, s.color, 10) + dot(p, "var(--card)", 5)).join("")
    : (s.pts.length > 1 ? `<polyline points="${s.pts.map(p => X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(" ")}" fill="none" stroke="${s.color}" stroke-width="2" vector-effect="non-scaling-stroke"/>` : "")
      + (s.pts.length < 80 ? s.pts.map(p => dot(p, s.color, 5)).join("") : "")).join("");
  const xsUniq = new Set(xs).size;
  return `<div class="card chart"><div class="label">${esc(title)}</div>${legend ? `<div class="legend">${legend}</div>` : ""}${
    all.length ? "" : `<div class="empty">${esc(empty)}</div>`}<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <line x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}" stroke="var(--line)"/>
    ${all.length > 1 ? `<text x="4" y="${T + 10}">${fmt(y1)}</text><text x="4" y="${H - B}">${fmt(y0)}</text>` : ""}
    ${all.length ? `<text x="${L}" y="${H - 8}">step ${x0}</text>` : ""}${xsUniq > 1 ? `<text x="${W - R}" y="${H - 8}" text-anchor="end">step ${x1}</text>` : ""}
    ${marks}</svg></div>`;
};
// Held-out evaluations go on the chart too: an eval loss next to the training loss shows
// overfitting (training loss falls while eval loss rises). Accuracy gets its own chart.
const evalLoss = metric === "loss" ? evalPts("eval/loss") : [];
const legend = evalLoss.length ? `<span class="key line"></span>Training loss <span class="key open"></span>Eval loss (held-out data)` : "";
// The chart is on the page from the start, so people know it is coming.
html += chart(metric === "loss" ? "Training loss by step" : "Reward by step",
  [{pts, color: "var(--accent)"}, {pts: evalLoss, color: "var(--ink)", open: true}], legend,
  fin || stop ? "No steps finished." : "Waiting for the first step.");
// Accuracy is drawn on a fixed 0-100% axis, so the size of a change reads honestly.
if (accPts.length >= 3) html += chart(accName + " by step (step 0 is the base model)",
  [{pts: accPts, color: "var(--ink)"}], "", "", accPct, accPct ? [0, 1] : null);
if (evals.length) html += `<h2>Evaluations</h2><table>${evals.map(e => `<tr><td class="t">${e.step === 0 ? "base model" : "after step " + e.step}</td><td>${
  esc(Object.entries(e.metrics || {}).filter(([, v]) => typeof v === "number").map(([k, v]) => k + " " + num(v)).join(" · "))}</td></tr>`).join("")}</table>`;
const describe = e => { const skip = new Set(["t", "elapsed_s", "event"]);
  return Object.entries(e).filter(([k, v]) => !skip.has(k) && v !== null && typeof v !== "object").map(([k, v]) => k + "=" + (typeof v === "number" ? num(v) : v)).join("  "); };
const recent = E.slice(-40).reverse();
html += `<h2>Recent events</h2><table>${recent.map(e => `<tr class="${e.event === "error" ? "err" : ""}"><td class="t">${dur(e.elapsed_s)}</td><td><b>${esc(e.event)}</b> ${esc(describe(e))}</td></tr>`).join("")}</table>`;
html += `<footer>${fin || stop ? "This run is over; the page no longer updates." : "Updates every __RELOAD_S__ seconds while the run is going."} The same events are in the <a href="progress.jsonl">event log</a> (progress.jsonl, next to this page).</footer>`;
app.innerHTML = html;
}
let D = JSON.parse(document.getElementById("data").textContent), ticking = false;
const liveElapsed = () => dur(Date.now() / 1000 - D.started_at);
render(D, false);
setInterval(() => { const el = document.getElementById("elapsed"); if (ticking && el) el.textContent = liveElapsed(); }, 1000);
// Served by the script: fetch the page and redraw in place, so scrolling is kept
// and a lost connection leaves the last update on screen. From disk: reload.
async function update() {
  try {
    const r = await fetch(location.pathname, {cache: "no-store"});
    if (!r.ok) throw new Error(r.status);
    const doc = new DOMParser().parseFromString(await r.text(), "text/html");
    D = JSON.parse(doc.getElementById("data").textContent);
    render(D, false);
  } catch (e) { render(D, true); }
  if (!D.finished) setTimeout(update, RELOAD_MS);
}
if (!D.finished) setTimeout(location.protocol.startsWith("http") ? update : () => location.reload(), RELOAD_MS);
</script></body></html>
""".replace("__RELOAD_S__", str(RELOAD_S)).replace("__GLYPH_URL__", _GLYPH.replace(" ", "%20")).replace("__GLYPH__", _GLYPH)
