#!/usr/bin/env python3
"""Score base / base+skill / tuned on serverless inference (SMI).

Usage (from ``training/``)::

    python -m training.examples.skill_to_weights.eval \\
        --skill pep8 --tuned-model skill-pep8-sft
"""

from __future__ import annotations

import argparse
import json

from . import common
from .grading import curve_for, load_jsonl, plot_curves, print_failures, sample_cases, score_samples, where


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from .specs import SPECS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill", required=True, choices=sorted(SPECS))
    p.add_argument(
        "--tuned-model",
        required=True,
        help="Promoted + SMI-loaded model id (short or accounts/.../models/...).",
    )
    p.add_argument("--draws", type=int, default=common.DRAWS)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--skip-base", action="store_true", help="Only score the tuned model.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    common.load_env()
    h = common.build_harness(args.skill, "eval", args.run_dir, skip_download=args.skip_download)
    common.preflight(h)
    client = common.inference_client()
    tuned = common.model_resource(args.tuned_model)
    common.require_serverless_inference(tuned)

    policies: list[tuple[str, str, str | None]] = []
    if not args.skip_base:
        policies.extend(
            [
                ("base", common.BASE_MODEL, None),
                ("skill", common.BASE_MODEL, h.skill.body),
            ]
        )
    policies.append(("tuned", tuned, None))

    series: dict[str, list[dict]] = {}
    for condition, model, skill_body in policies:
        samples_path = h.run_dir / f"{condition}_samples.jsonl"
        samples = sample_cases(
            client,
            model,
            h.test_cases,
            skill_body=skill_body,
            neutral_system=h.spec.neutral_system,
            condition=condition,
            n_draws=args.draws,
            path=samples_path,
            temperature=common.TEMPERATURE,
            reasoning_effort=common.REASONING_EFFORT,
        )
        judged_path = h.run_dir / f"{condition}_judgments.jsonl"
        score_samples(
            client if h.rubric.needs_judge else None,
            h.spec.judge_model,
            h.rubric,
            h.skill.body,
            h.test_cases,
            samples,
            judged_path,
            reasoning_effort=common.REASONING_EFFORT,
        )
        series[condition] = where(load_jsonl(judged_path), split="test", condition=condition)

    labels = {
        "base": "base, no skill",
        "skill": "base + skill",
        "tuned": "trained, no skill (SMI)",
    }
    labeled = {labels[k]: v for k, v in series.items()}
    print_failures(labeled, h.rubric.check_names)
    title = f"{h.spec.name}: {len(h.test_cases)} held-out x {args.draws} draws on SMI"
    curves_path = h.run_dir / "pass_curves.png"
    plot_curves(labeled, curves_path, title=title)
    summary = {
        name: {
            "pass@1": curve_for(rows)["pass_at"][0],
            "pass^4": curve_for(rows)["pass_pow"][-1] if args.draws >= 4 else None,
            "mean_pass": curve_for(rows)["mean_pass"],
            "n_judged": curve_for(rows)["n_judged"],
        }
        for name, rows in labeled.items()
    }
    (h.run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"plots: {curves_path}")
    print(f"tuned_model: {tuned}")
    return summary


if __name__ == "__main__":
    main()
