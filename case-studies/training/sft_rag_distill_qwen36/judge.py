"""Evaluation step B (paid, about $5-8 per 60-item run for both judges): score answers with two judges.

Two judges from different model families (Kimi K3 and DeepSeek V4.1 Flash by default) score each
answer 1-10 on six criteria and list concrete problems. Using two judges, and requiring a gain on
their average, guards against tuning to one judge's taste. Neither judge is the teacher or the
training-data filter. Writes data/judge/<split>/<name>.<judge>.jsonl and resumes. Each judgment stores
a fingerprint of the answer it scored, so regenerated answers are judged again and score.py ignores
judgments of answers that no longer exist.

    python judge.py tuned-s1 [--split dev] [--yes]
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from common import (DATA, EVAL_JUDGES, append_jsonl, chat, confirm_paid, est_tokens, estimate_usd, fingerprint,
                    overall_score, parse_json_object, read_jsonl, strip_think, sum_estimates, usd)

RUBRIC = """You review AI-written answers for a medical information service used by physicians in Japan. The service
must answer ONLY from the source documents in the prompt, in natural Japanese suitable for physicians. Some documents
are in English; the answer must still be entirely in Japanese. Some documents are about other topics and must not be
used for this question.

Score the ANSWER on each criterion from 1 (unacceptable) to 10 (excellent):
- naturalness: fluent, idiomatic Japanese in a register suited to physicians; no translationese.
- language_purity: no Chinese characters or phrasing, no untranslated English words or sentences; standard Japanese
  medical terms and katakana generic drug names. Common abbreviations (eGFR, HbA1c), units and trial names are fine.
- faithfulness: every statement is supported by the documents; numbers, doses and the direction of recommendations
  match; nothing invented; off-topic documents are not misapplied.
- completeness: answers every part of the question and follows format or length instructions.
- structure: clear and easy for a busy physician to scan.
- overall: could this answer be shown to physicians as is? Reserve 9-10 for answers you would not edit.

Be strict and calibrated. List up to 5 concrete problems, each quoting a short exact span from the answer.

Return ONLY JSON: {"naturalness": n, "language_purity": n, "faithfulness": n, "completeness": n, "structure": n,
"overall": n, "problems": [{"type": "language_mixing|unnatural|unfaithful|incomplete|structure|other", "quote": "...",
"note": "..."}]}"""


def has_valid_overall(row: dict) -> bool:
    """A saved judgment that score.py will use. Anything else is judged again on the next run."""
    try:
        overall_score(row["scores"])
    except (KeyError, TypeError, ValueError):
        return False
    return True


def judge_short(model: str) -> str:
    return model.split("/")[-1]


def judgment_key(judge_model: str, item: dict, answer: str) -> str:
    """What one judgment depends on: the judge, the prompt it saw and the answer it scored (without <think>)."""
    return fingerprint(judge_model, item["messages"][-1]["content"], strip_think(answer))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--judges", nargs="+", default=list(EVAL_JUDGES))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--yes", action="store_true", help="make the paid API calls")
    args = ap.parse_args()

    items = {it["id"]: it for it in read_jsonl(DATA / f"{args.split}_items.jsonl")}
    answers = {r["id"]: r["content"] for r in read_jsonl(DATA / "outputs" / args.split / f"{args.name}.jsonl")
               if r.get("content")}
    if not answers:
        raise SystemExit(f"No answers for {args.name}: run generate.py first.")

    jobs, costs = [], []
    for model in args.judges:
        out = DATA / "judge" / args.split / f"{args.name}.{judge_short(model)}.jsonl"
        done = {(r["id"], r.get("key")) for r in read_jsonl(out) if has_valid_overall(r)}
        todo = [i for i in answers if (i, judgment_key(model, items[i], answers[i])) not in done]
        jobs += [(model, out, i) for i in todo]
        costs.append(estimate_usd(model, sum(est_tokens(items[i]["messages"][-1]["content"] + answers[i]) + 700
                                             for i in todo), 700 * len(todo)))
    cost = sum_estimates(costs)
    print(f"{len(jobs)} judgments to make.")
    if not jobs:
        return
    confirm_paid("Judging", cost, args.yes)

    def one(job):
        model, out, iid = job
        key = judgment_key(model, items[iid], answers[iid])
        answer = strip_think(answers[iid])
        user = ("# PROMPT (source documents and the physician's question)\n" + items[iid]["messages"][-1]["content"]
                + "\n\n# ANSWER TO REVIEW\n" + answer)
        body = {"model": model, "temperature": 0, "max_tokens": 6000, "reasoning_effort": "low",
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": RUBRIC}, {"role": "user", "content": user}]}
        try:
            resp = chat(body)
            scores = parse_json_object(resp["choices"][0]["message"]["content"])
            overall_score(scores)
        except (RuntimeError, ValueError, KeyError, TypeError) as e:
            return out, {"id": iid, "key": key, "error": str(e)[:300]}
        return out, {"id": iid, "key": key, "scores": scores, "usd": usd(model, resp.get("usage"))}

    failed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for out, row in ex.map(one, jobs):
            append_jsonl(out, row)
            failed += "error" in row
            print(out.name, row["id"], row.get("error") or row["scores"].get("overall"), flush=True)
    if failed:
        sys.exit(f"{failed} judgments failed; rerun the same command to retry them before scoring.")


if __name__ == "__main__":
    main()
