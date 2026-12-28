"""Step 4 (paid, about $5-10 for ~900 prompts): sample teacher answers for every training prompt.

Three GLM 5.3 Flash samples per prompt (one at T=0.3, two at T=0.6; top_k 40, low reasoning effort).
More samples give the faithfulness filter more chances to find a clean answer. Writes
data/teacher.jsonl and resumes where it stopped. Each row stores a fingerprint of the model, prompt
and temperature, so after you edit the prompts (for example your own system prompt) the changed
prompts are sampled again instead of reusing answers to the old ones.

    python teacher.py [--yes]
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from common import (DATA, TEACHER, append_jsonl, chat, confirm_paid, est_tokens, estimate_usd, fingerprint, read_jsonl,
                    usd, with_reasoning)

OUT = DATA / "teacher.jsonl"
TEMPERATURES = {1: 0.3, 2: 0.6, 3: 0.6}
MAX_TOKENS = 4000


def sample_key(model: str, messages: list[dict], k: int) -> str:
    """What a cached teacher sample depends on; filter.py uses it to ignore samples of edited prompts."""
    return fingerprint(model, messages, TEMPERATURES[k])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=TEACHER)
    ap.add_argument("--samples", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--reasoning-effort", default="low", help='"default" leaves it to the model')
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--yes", action="store_true", help="make the paid API calls")
    args = ap.parse_args()

    prompts = {p["pid"]: p for p in read_jsonl(DATA / "train_prompts.jsonl")}
    if not prompts:
        raise SystemExit("No prompts yet: run build_prompts.py first.")
    done = {(r["pid"], r["k"], r.get("key")) for r in read_jsonl(OUT) if r.get("content")}
    todo = [(pid, k) for pid in prompts for k in range(1, args.samples + 1)
            if (pid, k, sample_key(args.model, prompts[pid]["messages"], k)) not in done]
    print(f"{len(todo)} teacher samples to draw for {len(prompts)} prompts.")
    if not todo:
        return
    in_tok = sum(est_tokens("".join(m["content"] for m in prompts[pid]["messages"])) for pid, _ in todo)
    confirm_paid("Teacher answers", estimate_usd(args.model, in_tok, 1500 * len(todo)), args.yes)

    def one(job):
        pid, k = job
        messages = prompts[pid]["messages"]
        body = with_reasoning({"model": args.model, "messages": messages, "temperature": TEMPERATURES[k],
                               "top_k": 40, "max_tokens": MAX_TOKENS}, args.reasoning_effort)
        key = sample_key(args.model, messages, k)
        try:
            resp = chat(body)
        except RuntimeError as e:
            return {"pid": pid, "k": k, "key": key, "error": str(e)[:300]}
        choice = resp["choices"][0]
        return {"pid": pid, "k": k, "key": key, "model": args.model,
                "content": (choice["message"].get("content") or "").strip(),
                "finish": choice.get("finish_reason"), "usd": usd(args.model, resp.get("usage"))}

    total, failed = 0.0, 0
    with ThreadPoolExecutor(args.workers) as ex:
        for i, row in enumerate(ex.map(one, todo)):
            append_jsonl(OUT, row)
            total += row.get("usd", 0.0)
            failed += "error" in row
            if i % 100 == 0 or "error" in row:
                print(i, row["pid"], row.get("error", "ok"), f"${total:.2f}", flush=True)
    print(f"Done. Spent about ${total:.2f}.")
    if failed:
        sys.exit(f"{failed} teacher samples failed; rerun teacher.py to retry them.")


if __name__ == "__main__":
    main()
