# RAG distillation: Japanese medical answers on Qwen3.6

Teach a small MoE model to answer like a stronger open model: faithful to the retrieved documents, in clean Japanese, even when the evidence is in English.

**Method:** Supervised fine-tuning on filtered teacher answers (distillation).

[All case studies](../README.md)

## What this study shows

A physician-facing RAG service retrieves English and Japanese reference documents and must answer only from them, in Japanese. Qwen3.6-35B-A3B is fast and cheap to serve for this, but out of the box it mistranslates numbers, borrows from off-topic documents, and leaves English words in its answers. A larger open model, GLM 5.3 Flash, does this task better.

This study distills GLM 5.3 Flash's answers into a LoRA adapter on Qwen3.6, using only synthetic data. The recipe below is the one that survived a long hill-climb. The section [What did not help](#what-did-not-help) is as important as the recipe: most things we tried after the first SFT made the model worse.

**Recorded result** (an earlier run of this recipe on a private evaluation set with a different system prompt and topic list; your numbers will differ):

- On a 60-item dev set from held-out topics (2 seeds, two judges), the adapter gained **+0.30** over an earlier, smaller SFT adapter, with a 90% confidence interval of +0.09 to +0.52. A second, independent training run gave the same gain.
- Answers containing English words fell about **3x**, and answers flagged as unfaithful fell to the teacher's level.
- On a separate 20-item test set, the served adapter scored about **+0.5** over base Qwen3.6, but still about **0.35 below the teacher**. The remaining gap is style (how natural the Japanese reads), not faithfulness.
- Serving the adapter at FP4 cost about **0.1** against the BF16 training sampler, mostly in language purity.

Scores are on a 1–10 judge scale averaged over Kimi K3 and DeepSeek V4.1 Flash. A gain smaller than about 0.15 on this set is within run-to-run noise.

## Start here

To see how the recipe measures, builds prompts and filters answers before you spend anything, open [`rag_distill_walkthrough.ipynb`](rag_distill_walkthrough.ipynb): it runs offline with no API key, and its paid cells stay off until you turn them on.

Use this folder inside the [Fireworks cookbook](https://github.com/fw-ai-external/cookbook). Install the cookbook from `training/` (`pip install -e .`, Python 3.11+); only `train.py` needs it, and the other scripts use the standard library. Run every script from this folder.

```bash
read -s FIREWORKS_API_KEY && export FIREWORKS_API_KEY  # never paste it into chat, code or a notebook
```

Training jobs, deployments, and sampling cost money on the account behind `FIREWORKS_API_KEY`. Every paid script prints its plan and a cost estimate and stops; it makes paid calls only when you rerun it with `--yes`. Estimates use the list prices in `common.py`, read from <https://fireworks.ai/pricing> when the study ran; check the page before you rely on them. Qwen3.6 is not on the free training tier, so training is paid. Delete the deployments you create when you are done.

## The recipe

| Step | Script | Cost (estimate) |
|---|---|---|
| 0. Decide how you will measure, before training | `topics.py` (dev and test topics), `score.py` | free |
| 1. Write synthetic documents | `gen_docs.py` | about $1 |
| 2. Write physician questions | `gen_questions.py` | under $1 |
| 3. Build RAG prompts and eval items | `build_prompts.py` | free |
| 4. Sample 3 teacher answers per prompt | `teacher.py` | $5–10 |
| 5. Keep one faithful answer per prompt | `filter.py judge`, `filter.py build` | $40–60 |
| 6. Train and promote the LoRA | `train.py` | $60–180 |
| 7. Deploy, generate, judge, compare | `generate.py`, `judge.py`, `score.py` | $50–80 plus deployment GPU time |

A straight run end to end costs roughly **$250–350** at list prices, including a few hours of deployment time for the base and tuned models. This is an estimate from the recorded token counts, not a quote.

### 0. Measure first

Decide how you will judge a change before you train anything. Every later decision is made against this.

- **Held-out topics.** `topics.py` splits topics into train (24), dev (4) and test (2). Dev and test documents never appear in training prompts, even as distractors (`build_prompts.py` asserts this). Splitting by question alone leaks: the model learns the documents.
- **Dev set for decisions, test set once.** You choose checkpoints, data and settings on the 60 dev items. Score the 20 test items once per finalist, at the end. We stopped tuning to the test set after noticing it had started to flatter an earlier model.
- **Two judges from different families.** `judge.py` uses Kimi K3 and DeepSeek V4.1 Flash. Neither is the teacher or the data filter. A gain has to show up in their average.
- **A paired win rule.** `score.py` compares each item with the incumbent's score on the same item and bootstraps a 90% interval. A change wins only with a gain of at least +0.15 and a lower bound above 0. Run 2 seeds per model, and a third for close calls.
- **Leak counts beside the score.** `score.py` also counts answers with English words or non-Japanese script, and "unfaithful" problems per answer. The overall score can hide these.

### 1–3. Synthetic data

```bash
python gen_docs.py --yes        # 4 English + 2 Japanese reference documents per topic (DeepSeek V4.1 Flash)
python gen_questions.py --yes   # varied physician questions per topic and source language
python build_prompts.py         # training prompts, data/dev_items.jsonl, data/test_items.jsonl
```

Each prompt holds 2–4 relevant documents and 2–4 distractors from other topics, shuffled; about one prompt per training topic is long (14–20 documents). Most questions are English-source, because restating English evidence faithfully in Japanese is where the base model fails.

Training prompts mix three formats: the standard system prompt you will serve (40%), a minimal one (25%), and varied ones with different document layouts, length instructions and no system prompt (35%). The mix teaches "answer from whatever context arrives" rather than one template. Replace `STANDARD_SYSTEM` in `common.py` with your production system prompt; evaluation always uses it.

### 4–5. Teacher answers and the faithfulness filter

```bash
python teacher.py --yes         # GLM 5.3 Flash, one sample at T=0.3 and two at T=0.6
python filter.py judge --yes    # automatic checks, then one review call per prompt
python filter.py build          # data/train.jsonl
```

The automatic checks drop answers that were cut off, contain English words or Chinese characters, or are under 300 characters. A reviewer model (Qwen3.8 Max, not one of the eval judges) then scores all surviving answers to a prompt in one call. `build` keeps the answer with faithfulness ≥ 9, overall ≥ 8 and no "unfaithful" problem, ranked by faithfulness and then completeness. Expect to keep roughly two thirds of the prompts.

Do not rank by the reviewer's naturalness score. On English-source questions, the reviewer rated the teacher's answers the least natural of three candidate teachers; both eval judges rated them the most natural. Selecting on the reviewer's taste gave no gain; filtering only for faithfulness and keeping the teacher's style gave the +0.30.

### 6. Train

```bash
python train.py --output-model-id qwen36-rag-distill-v1         # plan and estimate
python train.py --output-model-id qwen36-rag-distill-v1 --yes   # train and promote
```

Serverless LoRA SFT through the cookbook's `recipes/sft_loop.py`: rank 32, learning rate 1e-4, 2 epochs, batch size 8, renderer `qwen3_6_disable_thinking_interleaved` (no thinking), max sequence length 131,072. Training starts from the base model on all the data, not from a previous adapter. Epoch 2 beat epoch 1 by about 0.2 in the recorded run; to check that on your data, train a 1-epoch run as well and compare both on dev.

### 7. Deploy and evaluate

Deploy the **promoted model itself**, not the base model with the adapter loaded as an add-on. On B200 at FP4, Qwen3.6's MoE layers use a kernel without routed-expert LoRA support, so an add-on deployment fails at startup with `Routed-expert MoE LoRA is not supported`. Deploying the promoted model merges the adapter into the weights at load time and keeps the fast kernel. Run this yourself (see the [deployment guide](../../../skills/fireworks-training/references/deploy-and-troubleshoot.md) to pick a shape):

```bash
firectl deployment create "accounts/<ACCOUNT_ID>/models/qwen36-rag-distill-v1" \
  --deployment-id qwen36-rag-tuned --deployment-shape accounts/fireworks/deploymentShapes/<SHAPE> --wait
```

Deploy the base model the same way for the comparison, then:

```bash
TUNED="accounts/<ACCOUNT_ID>/models/qwen36-rag-distill-v1#accounts/<ACCOUNT_ID>/deployments/qwen36-rag-tuned"
for s in 1 2; do
  python generate.py tuned-s$s "$TUNED" --seed $s --yes && python judge.py tuned-s$s --yes
  # GLM 5.3 Flash always reasons and rejects reasoning_effort "none"
  python generate.py teacher-s$s accounts/fireworks/models/glm-5p3-flash --reasoning-effort low --seed $s --yes \
    && python judge.py teacher-s$s --yes
done
# ...and the same for base-s1, base-s2 on the base deployment
python score.py tuned teacher --vs base
```

`generate.py` and `judge.py` exit non-zero if any item failed; rerun the same command to fill the gaps. `score.py` refuses to compare a family with a missing answer or judgment, so a partial run cannot produce a win. A run name belongs to one model, seed and prompt set: use a new name (for example `tuned-ep1-s1`) for a different checkpoint.

When a candidate wins on dev, score it once on test with `--split test`. Delete the deployments afterwards.

## What did not help

Each of these was tried on top of the recipe above and scored on the same dev set. None beat it; several made it worse.

| Tried | Result |
|---|---|
| DPO on full-answer preference pairs | Learned content, not style; faithfulness dropped |
| DPO on minimal pairs targeting English leaks | Removed leaks, but faithfulness dropped |
| RL with a judge-score reward | Shorter, less complete answers |
| Selecting teacher answers by a reviewer's naturalness score | No gain (+0.10, not significant) |
| 1.6x more teacher data on new topics | Tie: every variant landed at the same score |
| A different strong teacher | Lost by 0.2–0.3 |
| Best-of-4 self-distillation from the adapter | Lost |
| LoRA rank 64 (the serverless maximum) | Tie with rank 32 over 3 seeds |
| Thinking mode | No gain, more latency |

The pattern: after one round of SFT on clean teacher answers, every preference or RL method we tried traded faithfulness for its target. Once more data, a bigger adapter and more selection all tied, the LoRA had plateaued. A full-parameter run trained, but it could not be served without calibration assets that a LoRA merge inherits from the base model, so it is not part of this study.

## Adapt it to your task

- **Your domain:** replace the topics in `topics.py`, the document kinds, and the question prompt in `gen_questions.py`. Keep the topic-level split.
- **Your prompt:** put your production system prompt in `common.STANDARD_SYSTEM` before building prompts.
- **Your teacher:** any model whose license allows training on its outputs. Check the license before you start.
- **Your judges:** pick two from different families, neither of them the teacher or the filter, and keep them fixed for the whole climb.

## Files

| File | Purpose |
|---|---|
| `topics.py` | Synthetic topics and the train/dev/test split |
| `common.py` | API calls, list prices, leak metrics, the three prompt formats |
| `gen_docs.py`, `gen_questions.py`, `build_prompts.py` | Synthetic data |
| `teacher.py`, `filter.py` | Teacher answers and the faithfulness filter |
| `train.py` | Serverless LoRA SFT and promotion |
| `generate.py`, `judge.py`, `score.py` | Evaluation and the paired win rule |
| `rag_distill_walkthrough.ipynb` | Offline walkthrough with recorded results; paid steps behind flags |
| `tests/test_pure.py` | Offline tests for the prompt builder, filter rule and bootstrap |

Generated data goes to `data/` and training logs to `train_runs/`; both are ignored by git. This study ships scripts and a walkthrough notebook, not a data bundle or recorded outputs.

## Offline checks

```bash
python -m unittest discover -s tests -v
```

No API key is needed, and nothing is sent.
