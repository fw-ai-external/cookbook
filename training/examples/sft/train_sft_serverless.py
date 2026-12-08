#!/usr/bin/env python3
"""Serverless SFT on a support-ticket triage task.

Fine-tunes a LoRA adapter on Fireworks serverless training: the run attaches to
a shared, already-running trainer pool, so there is no trainer job or
deployment to provision. Training is ``recipes/sft_loop.py`` with
``Config(serverless=True)``, which owns batching, DCP checkpoints, resume, and
promotion. This file only points the recipe at the bundled dataset.

Task: given a customer message, reply with a strict JSON object
``{"category": ..., "severity": ..., "needs_human": ...}``. The 72-row sample in
``data/support_triage_train.jsonl`` holds chat rows that end in the assistant
answer; loss should fall as the adapter learns the format and label mapping.

Usage (from ``training/``)::

    export FIREWORKS_API_KEY=fw_...
    python -m examples.sft.train_sft_serverless \\
        --output-model-id serverless-sft-triage-demo

    # free tier: one active free run per account per model
    python -m examples.sft.train_sft_serverless \\
        --base-model accounts/fireworks/models/glm-5p3-flash --training-tier free

    # continue a run in a new process: same --log-path, plus the
    # <account>/<run-id>/<checkpoint> reference the first run logged
    python -m examples.sft.train_sft_serverless \\
        --log-path <first run's log path> \\
        --init-from-checkpoint <account>/<run-id>/step-6

The terminal shows one line per milestone (connected, each step's loss,
checkpoints, evaluations when the recipe has an evaluation set, promotion) and prints links to a live run page and
an event log (``progress.jsonl``) in ``--log-path``. The recipe's detailed log
goes to ``train.log`` there.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from fireworks.training import sdk

import training.recipes.sft_loop as sft_loop
from training.model_defaults import resolve_tokenizer_model
from training.utils import WandBConfig
from training.utils import progress as progress_utils
from training.utils.serverless import gateway_root_url

DATASET = Path(__file__).resolve().parent / "data" / "support_triage_train.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serverless SFT on support-ticket triage")
    p.add_argument("--base-model", default="accounts/fireworks/models/kimi-k3")
    p.add_argument("--tokenizer-model", default="", help="Infer from --base-model unless overridden.")
    p.add_argument("--renderer-name", default="", help="Empty = infer from the tokenizer.")
    p.add_argument("--dataset", default=str(DATASET))
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=32768)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--dcp-save-interval", type=int, default=None, help="DCP step cadence; unset uses the recipe default.")
    p.add_argument("--sampler-save-interval", type=int, default=0, help="Promotable export step cadence; 0 disables step exports.")
    p.add_argument("--checkpoint-interval-minutes", type=float, default=None, help="Timed and epoch-end saves; unset uses the recipe default.")
    p.add_argument(
        "--log-path",
        default=f"./serverless_sft_logs/{time.strftime('%Y%m%d-%H%M%S')}",
        help="Holds dataloader.json; reuse it when continuing a run.",
    )
    p.add_argument(
        "--init-from-checkpoint",
        default=None,
        help="Continue from '<account>/<run-id>/<checkpoint>' saved by an earlier run.",
    )
    p.add_argument("--output-model-id", default=None, help="Promote the final checkpoint.")
    p.add_argument("--wandb-entity", default=None, help="Enables W&B logging.")
    p.add_argument(
        "--delete-session",
        default=None,
        metavar="NAME",
        help="Delete the training session NAME (accounts/<a>/trainingSessions/<id>) and exit. "
        "Uses the same API key and base URL as training, including training/.env.",
    )
    p.add_argument(
        "--training-tier",
        default=None,
        help="Serverless training tier: free or paid (default: paid). 'free' covers GLM 5.3 Flash and Inkling 2 Small.",
    )
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> sft_loop.Config:
    return sft_loop.Config(
        serverless=True,
        log_path=args.log_path,
        base_model=args.base_model,
        tokenizer_model=resolve_tokenizer_model(args.base_model, args.tokenizer_model),
        renderer_name=args.renderer_name,
        dataset=args.dataset,
        lora_rank=args.lora_rank,
        # The pool has no training shape to infer the sequence bound from.
        max_seq_len=args.max_seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dcp_save_interval=args.dcp_save_interval,
        sampler_save_interval=args.sampler_save_interval,
        checkpoint_interval_minutes=args.checkpoint_interval_minutes,
        init_from_checkpoint=args.init_from_checkpoint,
        output_model_id=args.output_model_id,
        training_tier=args.training_tier,
        wandb=WandBConfig(entity=args.wandb_entity, project="serverless-sft"),
    )


FREE_TIER_EXIT_CODE = 3
# Absent from published fireworks-ai before the tier release; "()" matches nothing.
_FREE_TIER_ERROR = getattr(sdk, "FreeTierError", ())


def main(argv: list[str] | None = None, *, log_to_file: bool = False) -> dict:
    args = parse_args(argv)
    if args.delete_session is not None:
        delete_session(args.delete_session)
        print(f"Deleted training session {args.delete_session}.")
        return {"deleted_session": args.delete_session}
    if log_to_file:
        progress_utils.log_to_file(args.log_path)
    config = build_config(args)
    try:
        return progress_utils.run_with_progress(
            sft_loop.main,
            config,
            run_dir=args.log_path,
            method="sft",
            title=f"Serverless SFT · {Path(args.log_path).name}",
            stop_hint="Ctrl-C stops the run. To continue, rerun with the same --log-path and --init-from-checkpoint.",
        )
    except _FREE_TIER_ERROR as exc:
        # The server's message names the fix (wait, switch tier or model).
        print(exc, file=sys.stderr)
        raise SystemExit(FREE_TIER_EXIT_CODE) from exc
    finally:
        # Success, failure or Ctrl-C: the session this run opened stays open.
        note = open_session_note(args.log_path)
        if note:
            print(note, file=sys.stderr)


# Only a training session: the SDK deletes whatever resource name it is given.
_SESSION_NAME = re.compile(r"accounts/[^/\s]+/trainingSessions/[^/\s]+")


def delete_session(name: str) -> None:
    """Delete a serverless training session with the key and base URL training uses.

    ``sft_loop`` loads ``training/.env`` on import, so a key kept only there
    works here too. Session management lives on the gateway root, not the
    training surface, so a ``FIREWORKS_BASE_URL`` that names a surface is trimmed.
    """
    if not _SESSION_NAME.fullmatch(name):
        raise SystemExit(
            f"--delete-session needs a training session name, accounts/<account>/trainingSessions/<id>; got {name!r}."
        )
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise SystemExit("FIREWORKS_API_KEY is not set (export it or put it in training/.env).")
    base_url = gateway_root_url(os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai"))
    client = sdk.FireworksClient(api_key=api_key, base_url=base_url)
    try:
        client.delete_training_session(name)
    finally:
        client.close()


def open_session_note(log_path: str) -> str:
    """Tell the user the run's training session is still open and how to delete it.

    The recipe leaves the session open (``close_session_on_exit`` is off) so a
    later process can still promote or resume from its checkpoints. An open
    session holds one of the account's training slots; on the free tier it is
    the account's one free run on that model, so the next free run is refused
    until the session is deleted.
    """
    path = Path(log_path) / progress_utils.PROGRESS_FILE
    session = ""
    try:
        with path.open() as f:
            for line in f:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("event") == "run_started":
                    # A resumed run appends to the same file; only this run's session counts.
                    session = ""
                elif event.get("event") == "session_started" and event.get("session"):
                    session = event["session"]
    except OSError:
        return ""
    if not session:
        return ""
    lines = [
        "",
        f"The training session {session} is still open. It holds one of your training slots",
        "(on the free tier, your one free run on this model) until you delete it.",
        "After you promote any checkpoint you want to keep, delete it:",
    ]
    if _SESSION_NAME.fullmatch(session):
        lines.append(f"  python -m training.examples.sft.train_sft_serverless --delete-session {session}")
    else:
        lines.append("  see https://docs.fireworks.ai/fine-tuning/training-api/serverless#step-3-clean-up")
    return "\n".join(lines)


if __name__ == "__main__":
    main(log_to_file=True)
