"""Step 6 (paid): serverless LoRA SFT of Qwen3.6-35B-A3B on data/train.jsonl, then promote the adapter.

The recipe that won: LoRA rank 32 (alpha 32), learning rate 1e-4, 2 epochs, batch size 8, no thinking
in the chat template, max sequence length 131,072 (the long prompts need it). The run attaches to the
shared serverless trainer pool, so there is no trainer to provision. The final adapter is promoted to
accounts/<your account>/models/<--output-model-id>, which you then deploy and evaluate (see README).

Without --yes the script only prints the plan and a cost estimate. Run it from this folder after
installing the cookbook (``pip install -e .`` in ``training/``).

    python train.py --output-model-id qwen36-rag-distill-v1           # plan only
    python train.py --output-model-id qwen36-rag-distill-v1 --yes     # train and promote
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from common import BASE_MODEL, CHARS_PER_TOKEN, DATA, SFT_PRICE_PER_M, confirm_paid, read_jsonl

# The base model, tokenizer and renderer go together. To adapt the study to another model, change all
# three (and the cost per token in common.py); there is deliberately no --base-model flag.
TOKENIZER = "Qwen/Qwen3.6-35B-A3B"
RENDERER = "qwen3_6_disable_thinking_interleaved"
MAX_SEQ_LEN = 131072


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-model-id", required=True, help="Model id to promote the final adapter to.")
    ap.add_argument("--dataset", default=str(DATA / "train.jsonl"))
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--training-tier", default="paid", choices=["paid", "free"],
                    help="Qwen3.6 is not on the free tier, so runs are paid.")
    ap.add_argument("--log-path", default=f"./train_runs/{time.strftime('%Y%m%d-%H%M%S')}")
    ap.add_argument("--yes", action="store_true", help="start the paid training run")
    return ap.parse_args(argv)


def estimate(dataset: str, epochs: int) -> tuple[int, int, float]:
    rows = read_jsonl(Path(dataset))
    if not rows:
        raise SystemExit(f"{dataset} is empty or missing: run filter.py build first.")
    chars = sum(len(m["content"]) for r in rows for m in r["messages"])
    tokens = int(chars / CHARS_PER_TOKEN) * epochs
    return len(rows), tokens, tokens / 1e6 * SFT_PRICE_PER_M


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    n_rows, tokens, cost = estimate(args.dataset, args.epochs)
    steps = math.ceil(n_rows / args.batch_size) * args.epochs
    print(json.dumps({"base_model": BASE_MODEL, "rows": n_rows, "epochs": args.epochs,
                      "batch_size": args.batch_size, "steps": steps, "lora_rank": args.lora_rank,
                      "learning_rate": args.learning_rate, "trained_tokens_estimate": tokens,
                      "training_tier": args.training_tier, "promote_to": args.output_model_id}, indent=1))
    confirm_paid("Training", cost, args.yes)

    # lazy: only this script needs the cookbook package; the other study scripts use the standard library.
    import training.recipes.sft_loop as sft_loop
    from training.utils import progress as progress_utils

    config = sft_loop.Config(
        serverless=True,
        training_tier=args.training_tier,
        log_path=args.log_path,
        base_model=BASE_MODEL,
        tokenizer_model=TOKENIZER,
        renderer_name=RENDERER,
        dataset=args.dataset,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_rank,
        max_seq_len=MAX_SEQ_LEN,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=5,
        grad_clip_norm=1.0,
        seed=0,
        eval_auto_carveout=True,  # holds out a few rows to log eval loss; selection uses the dev set
        output_model_id=args.output_model_id,
    )
    result = progress_utils.run_with_progress(
        sft_loop.main, config, run_dir=args.log_path, method="sft",
        title=f"Qwen3.6 RAG distillation · {args.output_model_id}", stop_hint="Ctrl-C stops the run.")
    print(json.dumps(dict(result), indent=1, default=str))


if __name__ == "__main__":
    main()
