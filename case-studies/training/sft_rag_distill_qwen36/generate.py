"""Evaluation step A (paid): answer the dev or test items with one model.

MODEL is a serverless model id (for the teacher or another reference model) or a deployment, written
"<model>#<deployment>" as in the Fireworks chat API. Deploy the base and tuned Qwen models to score
them; token usage on a deployment is not billed per token, you pay for its GPU time instead.

Sampling matches a typical production setting: temperature 0.3, top_k 40, max 2,200 tokens, no
reasoning. GLM 5.3 Flash always reasons and rejects "none", so pass --reasoning-effort low for it.
Run each model with 2 seeds on dev (3 for close calls). Writes data/outputs/<split>/<name>.jsonl and
resumes. A run name belongs to one model, seed, prompt set and reasoning setting: the script refuses
to mix answers, so use a new name when any of them changes.

    python generate.py base-s1 "accounts/<acct>/models/qwen3p6-35b-a3b#accounts/<acct>/deployments/<id>" --seed 1 --yes
    python generate.py teacher-s1 accounts/fireworks/models/glm-5p3-flash --reasoning-effort low --seed 1 --yes
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from common import (DATA, append_jsonl, chat, confirm_paid, est_tokens, estimate_usd, fingerprint, read_jsonl, usd,
                    with_reasoning)

MAX_TOKENS = 2200


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="run name, for example tuned-s1; score.py groups runs by the prefix before -s<N>")
    ap.add_argument("model")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reasoning-effort", default="none", help='"low" for GLM 5.3 Flash; "default" leaves it to the model')
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--yes", action="store_true", help="make the paid API calls")
    args = ap.parse_args()

    items = read_jsonl(DATA / f"{args.split}_items.jsonl")
    if not items:
        raise SystemExit("No evaluation items yet: run build_prompts.py first.")
    out = DATA / "outputs" / args.split / f"{args.name}.jsonl"
    keys = {it["id"]: fingerprint(args.model, it["messages"], args.seed, args.reasoning_effort) for it in items}
    existing = read_jsonl(out)
    stale = sorted({r["id"] for r in existing if r.get("key") != keys.get(r["id"])})
    if stale:
        raise SystemExit(f"{out} already holds answers made with a different model, seed, prompt or reasoning setting "
                         f"({len(stale)} items, for example {stale[0]}). Use a new run name, or delete the file.")
    done = {r["id"] for r in existing if r.get("content")}
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(todo)} of {len(items)} {args.split} items to answer with {args.model}.")
    if not todo:
        return
    in_tok = sum(est_tokens("".join(m["content"] for m in it["messages"])) for it in todo)
    confirm_paid("Generation (per-token part only)", estimate_usd(args.model, in_tok, 1200 * len(todo)), args.yes)

    def one(it):
        body = with_reasoning({"model": args.model, "messages": it["messages"], "temperature": 0.3, "top_k": 40,
                               "max_tokens": MAX_TOKENS, "seed": args.seed}, args.reasoning_effort)
        row = {"id": it["id"], "key": keys[it["id"]]}
        try:
            resp = chat(body)
        except RuntimeError as e:
            return row | {"error": str(e)[:300]}
        choice = resp["choices"][0]
        return row | {"content": choice["message"].get("content") or "", "finish": choice.get("finish_reason"),
                      "usd": usd(args.model, resp.get("usage"))}

    failed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for row in ex.map(one, todo):
            append_jsonl(out, row)
            failed += "error" in row
            print(args.name, row["id"], row.get("error") or f"{len(row['content'])} chars, {row['finish']}", flush=True)
    if failed:
        sys.exit(f"{failed} items failed; rerun the same command to retry them before judging.")


if __name__ == "__main__":
    main()
