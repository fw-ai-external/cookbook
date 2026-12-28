"""Evaluation step C (free, local): summarize runs and compare a candidate with the incumbent.

A family's runs are exactly <family>-s1, <family>-s2, ... (one per seed). Per item, each judge's overall
score is averaged over seeds. Every run must have an answer for every item and a current judgment from
every judge; otherwise the family is reported as incomplete and not compared, so gaps cannot produce a
false win. The paired gain is the mean over items of the candidate
minus the incumbent, averaged over both judges, with a 90% bootstrap interval over items.

Win rule: gain >= +0.15 and the interval's lower bound > 0. With 60 items and 2 seeds, run-to-run noise
is about +/-0.1 to 0.15, so smaller "wins" are not trustworthy.

    python score.py tuned base teacher --vs base
    python score.py tuned --vs base --split test
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path
from statistics import mean

from common import DATA, EVAL_JUDGES, leak_metrics, overall_score, read_jsonl
from judge import has_valid_overall, judge_short, judgment_key

MIN_GAIN = 0.15


def paired_bootstrap(diffs: list[float], n_boot: int = 5000, seed: int = 0, level: float = 0.90) -> tuple[float, float, float]:
    """Mean of paired differences and its bootstrap confidence interval (resampling items)."""
    if not diffs:
        raise ValueError("no paired items")
    rng = random.Random(seed)
    boots = sorted(mean(rng.choice(diffs) for _ in diffs) for _ in range(n_boot))
    tail = (1 - level) / 2
    return mean(diffs), boots[int(tail * n_boot)], boots[min(n_boot - 1, int((1 - tail) * n_boot))]


def is_win(gain: float, lower: float, min_gain: float = MIN_GAIN) -> bool:
    return gain >= min_gain and lower > 0


def find_runs(out_dir: Path, family: str) -> list[str]:
    """Runs of exactly this family: <family>-s1, <family>-s2, ... (not <family>-short-s1)."""
    pattern = re.compile(rf"{re.escape(family)}-s\d+")
    return sorted(p.stem for p in out_dir.glob("*.jsonl") if pattern.fullmatch(p.stem))


def load_family(family: str, split: str, judges: list[str], data_dir: Path = DATA) -> dict:
    """Per-item scores of a family, averaged over seeds. "missing" lists every gap: a missing answer, a missing
    judge file, or an answer a judge has not scored. A family with gaps is reported but never compared."""
    items = {it["id"]: it for it in read_jsonl(data_dir / f"{split}_items.jsonl")}
    out_dir, judge_dir = data_dir / "outputs" / split, data_dir / "judge" / split
    runs = find_runs(out_dir, family)
    missing = [] if runs else [f"no runs named {family}-s<N> in {out_dir}"]
    per_item: dict[str, dict[str, list[float]]] = {}
    unfaithful: dict[str, list[int]] = {j: [] for j in judges}
    en_leaks = other_leaks = n_answers = 0
    for run in runs:
        answers = {r["id"]: r["content"] for r in read_jsonl(out_dir / f"{run}.jsonl") if r.get("content")}
        if gaps := [i for i in items if i not in answers]:
            missing.append(f"{run}: {len(gaps)} of {len(items)} items have no answer (rerun generate.py)")
        for text in answers.values():
            m = leak_metrics(text)
            n_answers += 1
            en_leaks += m["en_words"] > 0
            other_leaks += m["other_script"] > 0
        for j in judges:
            path = judge_dir / f"{run}.{judge_short(j)}.jsonl"
            if not path.exists():
                missing.append(f"{path} does not exist (run judge.py {run})")
                continue
            scored: dict[str, dict] = {}
            for row in read_jsonl(path):
                iid = row.get("id")
                if "scores" not in row or iid not in answers or iid not in items:
                    continue
                if row.get("key") != judgment_key(j, items[iid], answers[iid]):
                    continue  # a judgment of an answer that has since been regenerated
                if not has_valid_overall(row):
                    continue
                scored[iid] = row["scores"]
            if gaps := [i for i in answers if i not in scored]:
                missing.append(f"{path.name}: {len(gaps)} answers not judged (rerun judge.py {run})")
            for iid, sc in scored.items():
                per_item.setdefault(iid, {}).setdefault(j, []).append(overall_score(sc))
                problems = sc.get("problems") or []
                unfaithful[j].append(sum(isinstance(p, dict) and p.get("type") == "unfaithful" for p in problems))
    scores = {i: {j: mean(v[j]) for j in judges} for i, v in per_item.items() if all(v.get(j) for j in judges)}
    return {"runs": runs, "items": scores, "missing": missing,
            "unfaithful": {j: mean(v) if v else float("nan") for j, v in unfaithful.items()},
            "en": en_leaks, "other": other_leaks, "n": n_answers}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("families", nargs="+")
    ap.add_argument("--vs", help="incumbent family to compare against")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--judges", nargs="+", default=list(EVAL_JUDGES))
    ap.add_argument("--data-dir", type=Path, default=DATA, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if not read_jsonl(args.data_dir / f"{args.split}_items.jsonl"):
        raise SystemExit(f"No {args.split} items: run build_prompts.py first.")

    base = None
    if args.vs:
        base = load_family(args.vs, args.split, args.judges, args.data_dir)
        if base["missing"]:
            raise SystemExit(f"Incumbent {args.vs} is incomplete, so nothing can be compared with it:\n  "
                             + "\n  ".join(base["missing"]))
    for fam in args.families:
        d = load_family(fam, args.split, args.judges, args.data_dir)
        if d["missing"]:
            print(f"{fam}: INCOMPLETE, not scored:\n  " + "\n  ".join(d["missing"]))
            continue
        per_judge = {judge_short(j): round(mean(v[j] for v in d["items"].values()), 2) for j in args.judges}
        line = (f"{fam}: runs={len(d['runs'])} items={len(d['items'])} {per_judge} "
                f"unfaithful/answer={ {judge_short(j): round(v, 2) for j, v in d['unfaithful'].items()} } "
                f"english_answers={d['en']}/{d['n']} other_script_answers={d['other']}/{d['n']}")
        if base and fam != args.vs:
            ids = sorted(d["items"])
            diffs = [mean(d["items"][i][j] - base["items"][i][j] for j in args.judges) for i in ids]
            gain, lo, hi = paired_bootstrap(diffs)
            line += f" | vs {args.vs}: {gain:+.2f} (90% CI {lo:+.2f}, {hi:+.2f}) win={is_win(gain, lo)}"
        print(line)
        if len(d["runs"]) < 2:
            print(f"  note: {fam} has {len(d['runs'])} seed; run at least 2 before trusting a win")


if __name__ == "__main__":
    main()
