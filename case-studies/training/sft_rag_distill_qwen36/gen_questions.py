"""Step 2 (paid, under $2): write Japanese physician questions for each topic from its documents.

English-source questions come from a topic's English documents, Japanese-source ones from its Japanese
documents. Counts per split are in topics.QUESTIONS. Writes data/questions.jsonl with
{"topic", "split", "lang", "qid", "question"} and resumes per (topic, lang).

    python gen_questions.py [--yes]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from common import DATA, GENERATOR, chat, confirm_paid, estimate_usd, parse_json_object, read_jsonl
from gen_docs import doc_path
from topics import ALL, N_DOCS, QUESTIONS, SPLIT

OUT = DATA / "questions.jsonl"

PROMPT = """以下は「{topic}」に関する医師向けの参考資料です。

{docs}

この資料を検索結果として受け取る医療情報アプリに、日本の医師が入力しそうな質問を{n}個作成してください。

条件：
- すべて日本語で、実際の医師が書くような文体にしてください（丁寧な依頼文、短い問いかけ、症例を添えた相談などを混ぜる）。
- 種類を幅広くしてください：エビデンスの要約、薬剤の比較・使い分け、用量や腎機能・肝機能に応じた調整、禁忌・副作用・相互作用、モニタリング、特定の患者像（年齢・併存疾患・検査値を含む症例）への当てはめ、患者への説明のポイントなど。
- {n}個のうち{k}個は、表形式・箇条書き・患者向けのやさしい説明など、回答の形式を指定する質問にしてください。
- {n}個のうち1個は、資料に一部しか答えが書かれていない内容を含む質問にしてください。
- 資料の番号や「資料によると」といった表現は質問に入れないでください。
- 質問ごとに長さを変えてください（20字程度〜200字程度）。

JSONのみを出力してください：{{"questions": ["...", "..."]}}"""


def docs_text(topic_id: str, lang: str) -> str:
    return "\n\n".join(f"<document>\n{doc_path(topic_id, lang, k).read_text().strip()}\n</document>"
                       for k in range(N_DOCS[lang]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=GENERATOR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--yes", action="store_true", help="make the paid API calls")
    args = ap.parse_args()

    done = {(r["topic"], r["lang"]) for r in read_jsonl(OUT)}
    todo = [(tid, ja, lang) for tid, _, ja in ALL for lang in ("en", "ja") if (tid, lang) not in done]
    print(f"{len(todo)} (topic, language) batches to write.")
    if not todo:
        return
    in_tok = sum(N_DOCS[lang] * 3500 for _, _, lang in todo)
    confirm_paid("Questions", estimate_usd(args.model, in_tok, 1500 * len(todo)), args.yes)

    def one(job):
        tid, ja, lang = job
        n = QUESTIONS[SPLIT[tid]][lang]
        k = max(1, n // 4)
        body = {"model": args.model, "max_tokens": 6000, "temperature": 0.9, "reasoning_effort": "none",
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": PROMPT.format(topic=ja, docs=docs_text(tid, lang), n=n, k=k)}]}
        error = ""
        for _ in range(3):
            try:
                resp = chat(body)
                qs = parse_json_object(resp["choices"][0]["message"]["content"])["questions"]
            except (RuntimeError, ValueError, KeyError, json.JSONDecodeError) as e:
                error = repr(e)
                continue
            qs = [q.strip() for q in qs if isinstance(q, str) and len(q.strip()) >= 8]
            if len(qs) >= n - 1:
                return [{"topic": tid, "split": SPLIT[tid], "lang": lang, "qid": f"{tid}.{lang}.q{i}", "question": q}
                        for i, q in enumerate(qs[:n])]
        print(f"FAILED {tid} {lang}: {error}", flush=True)
        return []

    failed = 0
    with ThreadPoolExecutor(args.workers) as ex, OUT.open("a") as f:
        for rows in ex.map(one, todo):
            failed += not rows
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if rows:
                print(f"{rows[0]['topic']} {rows[0]['lang']}: {len(rows)} questions", flush=True)
    if failed:
        sys.exit(f"{failed} question batches failed; rerun to retry them.")


if __name__ == "__main__":
    main()
