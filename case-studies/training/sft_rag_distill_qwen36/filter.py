"""Step 5: keep one faithful teacher answer per prompt and write the SFT dataset.

  judge (paid, ~$40-60 for ~900 prompts): automatic checks first (finished, no English words, no
        Chinese or other scripts, >= 300 characters), then a reviewer model scores every surviving
        candidate of a prompt in one call, with the documents sent once.
  build (free): keep the candidate with faithfulness >= 9, overall >= 8 and no "unfaithful" problem,
        ranked by (faithfulness, completeness). Naturalness is deliberately NOT used to rank: the
        reviewer's sense of natural Japanese disagreed with the evaluation judges, and selecting on it
        erased the gain.

    python filter.py judge [--yes]
    python filter.py build
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from common import (DATA, FILTER_JUDGE, append_jsonl, chat, confirm_paid, est_tokens, estimate_usd, fingerprint,
                    leak_metrics, parse_json_object, read_jsonl, usd, write_jsonl)
from teacher import sample_key

SCORES = DATA / "filter_scores.jsonl"
MIN_CHARS = 300

RUBRIC = """You review AI-written answers for a medical information service used by physicians in Japan.
The service must answer ONLY from the source documents in the prompt, entirely in Japanese. Some documents are in
English. Some documents are distractors about OTHER topics and must not be used for the question's topic.

You will see several candidate answers (A, B, C, ...) to the same prompt. Score EACH one independently, 1 to 10:
- faithfulness: every statement is supported by the relevant documents; numbers, doses, thresholds and the direction
  of each recommendation match; nothing invented; nothing taken from a distractor; nothing attributed to the wrong drug,
  population or document. This is the most important criterion.
- completeness: answers every part of the question and follows any length or format instruction; says so when the
  documents do not cover something.
- naturalness: fluent Japanese suitable for physicians.
- overall: could this answer be shown to a physician without edits? Reserve 9-10 for answers you would not edit.
List up to 5 concrete problems per answer, quoting the exact span. Use type "unfaithful" for any factual error,
distractor use or misattribution.

Return ONLY JSON: {"A": {"faithfulness": n, "completeness": n, "naturalness": n, "overall": n,
"problems": [{"type": "unfaithful|incomplete|unnatural|language_mixing|other", "quote": "...", "note": "..."}]},
"B": {...}}"""


def is_clean(row: dict) -> bool:
    if row.get("finish") != "stop" or not row.get("content"):
        return False
    m = leak_metrics(row["content"])
    return m["en_words"] == 0 and m["other_script"] == 0 and m["chars"] >= MIN_CHARS


def passes(score: dict | None) -> bool:
    """The keep rule: faithfulness >= 9, overall >= 8 and no problem typed "unfaithful"."""
    if not isinstance(score, dict):
        return False
    try:
        faithful = float(score.get("faithfulness", 0)) >= 9
        overall = float(score.get("overall", 0)) >= 8
    except (TypeError, ValueError):
        return False
    problems = score.get("problems") or []
    return faithful and overall and not any(isinstance(p, dict) and p.get("type") == "unfaithful" for p in problems)


def best_candidate(scores: dict[str, dict]) -> str | None:
    """Among passing candidates, the one with the highest (faithfulness, completeness); never naturalness."""
    best, best_key = None, None
    for name, score in sorted(scores.items()):
        if not passes(score):
            continue
        key = (float(score["faithfulness"]), float(score.get("completeness", 0) or 0))
        if best_key is None or key > best_key:
            best, best_key = name, key
    return best


def candidates(prompts: dict[str, dict], rows: list[dict] | None = None) -> dict[str, dict[str, str]]:
    """Clean teacher answers per prompt, skipping samples drawn for an older version of the prompt."""
    out: dict[str, dict[str, str]] = {}
    for row in read_jsonl(DATA / "teacher.jsonl") if rows is None else rows:
        prompt = prompts.get(row["pid"])
        if prompt is None or not is_clean(row):
            continue
        if row.get("key") != sample_key(row.get("model", ""), prompt["messages"], row["k"]):
            continue
        out.setdefault(row["pid"], {})[f"t{row['k']}"] = row["content"]  # a later sample replaces an earlier one
    return out


def review_key(model: str, prompt: dict, cand: dict[str, str]) -> str:
    """What a review depends on: a new or changed candidate, or an edited prompt, makes the prompt pending again."""
    return fingerprint(model, prompt["messages"], sorted(cand.items()))


def parse_scores(parsed: dict, labels: dict[str, str]) -> dict[str, dict]:
    """Map the reviewer's A/B/C labels back to candidate names; a reply with none of them is an error."""
    scores = {labels[k]: v for k, v in parsed.items() if k in labels and isinstance(v, dict)}
    if not scores:
        raise ValueError(f"reply has none of the labels {sorted(labels)}: {sorted(parsed)[:5]}")
    return scores


def judge(args, prompts: dict[str, dict]) -> None:
    cands = candidates(prompts)
    done = {(r["pid"], r.get("key")) for r in read_jsonl(SCORES) if "scores" in r}
    todo = [(pid, c) for pid, c in cands.items() if (pid, review_key(args.model, prompts[pid], c)) not in done]
    print(f"{len(todo)} prompts to review ({len(cands)} have at least one clean answer).")
    if not todo:
        return
    in_tok = sum(est_tokens(prompts[pid]["messages"][-1]["content"] + "".join(c.values())) + 600 for pid, c in todo)
    out_tok = sum(500 * len(c) for _, c in todo)
    confirm_paid("Faithfulness review", estimate_usd(args.model, in_tok, out_tok), args.yes)

    def one(job):
        pid, cand = job
        key = review_key(args.model, prompts[pid], cand)
        order = list(cand.items())
        random.Random(pid).shuffle(order)  # hide which sample is which
        labels = {chr(65 + i): name for i, (name, _) in enumerate(order)}
        user = ("# PROMPT GIVEN TO THE ASSISTANT (source documents and question)\n"
                + prompts[pid]["messages"][-1]["content"] + "\n\n"
                + "\n\n".join(f"# ANSWER {lab}\n{cand[name]}" for lab, name in labels.items()))
        body = {"model": args.model, "temperature": 0, "max_tokens": 6000, "reasoning_effort": "none",
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": RUBRIC}, {"role": "user", "content": user}]}
        try:
            resp = chat(body)
            scores = parse_scores(parse_json_object(resp["choices"][0]["message"]["content"]), labels)
        except (RuntimeError, ValueError, KeyError, TypeError) as e:
            return {"pid": pid, "key": key, "error": str(e)[:300]}
        return {"pid": pid, "key": key, "scores": scores, "usd": usd(args.model, resp.get("usage"))}

    total, failed = 0.0, 0
    with ThreadPoolExecutor(args.workers) as ex:
        for i, row in enumerate(ex.map(one, todo)):
            append_jsonl(SCORES, row)
            total += row.get("usd", 0.0)
            failed += "error" in row
            if i % 50 == 0 or "error" in row:
                print(i, row["pid"], row.get("error", "ok"), f"${total:.2f}", flush=True)
    print(f"Done. Spent about ${total:.2f}.")
    if failed:
        sys.exit(f"{failed} reviews failed; rerun filter.py judge to retry them before build.")


def build(args, prompts: dict[str, dict]) -> None:
    cands = candidates(prompts)
    current = {pid: review_key(args.model, prompts[pid], c) for pid, c in cands.items()}
    scores = {r["pid"]: r["scores"] for r in read_jsonl(SCORES)
              if "scores" in r and r.get("key") == current.get(r["pid"])}
    stale = sum(pid not in scores for pid in cands)
    if stale:
        print(f"note: {stale} prompts with clean answers have no current review; run filter.py judge first")
    rows, kept = [], []
    for pid, prompt in prompts.items():
        name = best_candidate(scores.get(pid, {}))
        if name:
            rows.append({"messages": prompt["messages"] + [{"role": "assistant", "content": cands[pid][name]}]})
            kept.append(prompt)
    random.Random(0).shuffle(rows)
    write_jsonl(DATA / "train.jsonl", rows)
    print(f"kept {len(rows)} of {len(prompts)} prompts ({len(cands)} had a clean answer, {len(scores)} reviewed)")
    print("by format", dict(Counter(p["fmt"] for p in kept)), "by source language", dict(Counter(p["lang"] for p in kept)),
          "long", sum(p["len"] == "long" for p in kept))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["judge", "build"])
    ap.add_argument("--model", default=FILTER_JUDGE, help="reviewer model; build must use the same one as judge")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--yes", action="store_true", help="make the paid API calls (judge only)")
    args = ap.parse_args()
    prompts = {p["pid"]: p for p in read_jsonl(DATA / "train_prompts.jsonl")}
    if not prompts:
        raise SystemExit("No prompts yet: run build_prompts.py first.")
    judge(args, prompts) if args.cmd == "judge" else build(args, prompts)


if __name__ == "__main__":
    main()
