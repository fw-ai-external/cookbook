"""Step 1 (paid, about $1): write synthetic reference documents for every topic.

Per topic: 4 English documents (guideline, trials, drug information, practical review) and 2 Japanese
ones (guideline, drug information), about 3K tokens each. Dev and test topics get documents too,
because their evaluation items are built from them. Writes data/docs/<topic>.<lang>.<k>.txt and
skips files that already exist, so an interrupted run resumes.

    python gen_docs.py            # print the estimate only
    python gen_docs.py --yes      # make the calls
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from common import DATA, GENERATOR, chat, confirm_paid, estimate_usd, usd
from topics import ALL, EN_KINDS, JA_KINDS

EN_PROMPT = """Write {kind} about: {topic}.
Audience: physicians. Length: about 2,200-2,600 English words. Use realistic structure (headings, numbered
recommendations, a plain-text table or two, specific doses, numbers, percentages, trial names, caveats). Write it as
a real reference document would read; do not mention that it is generated, and do not add a preamble or closing
remarks. Output only the document."""

JA_PROMPT = """次のテーマについて、{kind}を日本語で作成してください：{topic}
対象読者は医師です。分量は約5,000〜6,000字。実際の参考資料のような構成（見出し、番号付きの推奨、テキストの表を1〜2個、具体的な用量・数値・割合・試験名・注意点）にしてください。生成された文書であることには触れず、前置きや締めの言葉は書かないでください。文書本文のみを出力してください。"""

OUT_TOKENS = 3500  # typical document length, for the estimate


def doc_path(topic_id: str, lang: str, k: int):
    return DATA / "docs" / f"{topic_id}.{lang}.{k}.txt"


def jobs() -> list[tuple[str, str, int, str]]:
    out = []
    for tid, en, ja in ALL:
        out += [(tid, "en", k, EN_PROMPT.format(kind=kind, topic=en)) for k, kind in enumerate(EN_KINDS)]
        out += [(tid, "ja", k, JA_PROMPT.format(kind=kind, topic=ja)) for k, kind in enumerate(JA_KINDS)]
    return [j for j in out if not doc_path(*j[:3]).exists()]


def write_doc(job: tuple[str, str, int, str], model: str) -> tuple[tuple, str, float]:
    """Write one document. Returns (job, error or "", cost); an empty reply writes no file, so a rerun retries it."""
    tid, lang, k, prompt = job
    body = {"model": model, "max_tokens": 7000, "temperature": 0.7, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": prompt}]}
    try:
        resp = chat(body)
    except RuntimeError as e:
        return job, f"FAILED {e}", 0.0
    cost = usd(model, resp.get("usage"))
    text = (resp["choices"][0]["message"].get("content") or "").strip()
    if not text:
        return job, "FAILED empty response", cost
    path = doc_path(tid, lang, k)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return job, "", cost


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=GENERATOR)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--yes", action="store_true", help="make the paid API calls")
    args = ap.parse_args()

    todo = jobs()
    print(f"{len(todo)} documents to write ({len(ALL)} topics).")
    if not todo:
        return
    confirm_paid("Documents", estimate_usd(args.model, 300 * len(todo), OUT_TOKENS * len(todo)), args.yes)

    total, failed = 0.0, 0
    with ThreadPoolExecutor(args.workers) as ex:
        for job, error, cost in ex.map(lambda j: write_doc(j, args.model), todo):
            total += cost
            failed += bool(error)
            print(f"{job[0]}.{job[1]}.{job[2]}: {error or 'ok'}", flush=True)
    print(f"Done. Spent about ${total:.2f}.")
    if failed:
        sys.exit(f"{failed} documents failed and were not written; rerun to retry them.")


if __name__ == "__main__":
    main()
