"""Step 3 (free, local): turn questions and documents into RAG prompts.

Each prompt mixes 2-4 relevant documents from the question's topic with 2-4 distractor documents from
other topics, shuffled, so the model must ignore what is off-topic. About one prompt per training topic
is "long" (14-20 documents). Training prompts use the format mix in common.FORMAT_WEIGHTS and draw
distractors only from training topics. Dev and test items use the standard (served) format.

Writes data/train_prompts.jsonl, data/dev_items.jsonl and data/test_items.jsonl.

    python build_prompts.py
"""

from __future__ import annotations

import random
from collections import Counter

from common import DATA, build_messages, pick_format, read_jsonl, write_jsonl
from gen_docs import doc_path
from topics import DEV, N_DOCS, TEST, TRAIN

DocRef = tuple[str, int]  # (topic_id, document index)


def select_docs(rng: random.Random, topic: str, lang: str, pool: list[str], long: bool = False) -> list[DocRef]:
    """Pick relevant and distractor documents for one prompt, shuffled.

    Relevant documents come from ``topic``; distractors come from other topics in ``pool``.
    """
    others = [t for t in pool if t != topic]
    if long:
        rel = [(topic, k) for k in range(N_DOCS[lang])]
        candidates = [(t, k) for t in others for k in range(N_DOCS[lang])]
        n_total = rng.randint(14, 20)
        dis = rng.sample(candidates, min(len(candidates), n_total - len(rel)))
    else:
        n_rel = min(N_DOCS[lang], rng.choice([2, 3, 3, 4]) if lang == "en" else 2)
        rel = [(topic, k) for k in rng.sample(range(N_DOCS[lang]), n_rel)]
        dis = [(t, rng.randrange(N_DOCS[lang])) for t in rng.sample(others, min(len(others), rng.choice([2, 3, 3, 4])))]
    refs = rel + dis
    rng.shuffle(refs)
    return refs


def load_docs(refs: list[DocRef], lang: str) -> list[str]:
    return [doc_path(t, lang, k).read_text().strip() for t, k in refs]


def main() -> None:
    questions = read_jsonl(DATA / "questions.jsonl")
    if not questions:
        raise SystemExit("No questions yet: run gen_docs.py and gen_questions.py first.")
    train_ids = [t[0] for t in TRAIN]
    all_ids = train_ids + [t[0] for t in DEV + TEST]

    train, dev, test = [], [], []
    for q in questions:
        rng = random.Random("prompt-" + q["qid"])
        if q["split"] == "train":
            refs = select_docs(rng, q["topic"], q["lang"], train_ids)
            fmt = pick_format(rng)
            train.append({"pid": q["qid"], "topic": q["topic"], "lang": q["lang"], "len": "short", "fmt": fmt,
                          "question": q["question"], "doc_refs": refs,
                          "messages": build_messages(q["question"], load_docs(refs, q["lang"]), fmt, rng)})
        else:
            refs = select_docs(rng, q["topic"], q["lang"], all_ids)
            item = {"id": q["qid"], "topic": q["topic"], "lang": q["lang"], "len": "short", "question": q["question"],
                    "doc_refs": refs, "messages": build_messages(q["question"], load_docs(refs, q["lang"]), "standard")}
            (dev if q["split"] == "dev" else test).append(item)

    rng = random.Random("long")
    for tid in train_ids:
        lang = "en" if rng.random() < 0.75 else "ja"
        cands = [q for q in questions if q["topic"] == tid and q["lang"] == lang]
        if not cands:
            continue
        q = rng.choice(cands)
        refs = select_docs(rng, tid, lang, train_ids, long=True)
        fmt = pick_format(rng)
        train.append({"pid": "long." + q["qid"], "topic": tid, "lang": lang, "len": "long", "fmt": fmt,
                      "question": q["question"], "doc_refs": refs,
                      "messages": build_messages(q["question"], load_docs(refs, lang), fmt, rng)})

    held_out = {t[0] for t in DEV + TEST}
    assert not any({t for t, _ in r["doc_refs"]} & held_out for r in train), "held-out documents leaked into training"
    write_jsonl(DATA / "train_prompts.jsonl", train)
    write_jsonl(DATA / "dev_items.jsonl", dev)
    write_jsonl(DATA / "test_items.jsonl", test)
    print(f"train prompts: {len(train)} {dict(Counter(r['fmt'] for r in train))}, "
          f"English-source {sum(r['lang'] == 'en' for r in train)}, long {sum(r['len'] == 'long' for r in train)}")
    print(f"dev items: {len(dev)}, test items: {len(test)}")


if __name__ == "__main__":
    main()
