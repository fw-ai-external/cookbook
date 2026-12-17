#!/usr/bin/env python3
"""Serverless SFT starter: a first LoRA job on a public Hugging Face example or your data.

``--model`` picks the base model: ``muse-glimmer-30b`` (default) or
``glm-5p3-flash``. GLM 5.3 Flash trains for ``$0`` on the free Serverless
Training tier when ``FIREWORKS_TRAINING_TIER=free`` is set: one active free run
per model per account, and the account needs a payment method on file
(https://docs.fireworks.ai/fine-tuning/training-api/free-training). Without it,
GLM 5.3 Flash trains at the live rate. The Muse Glimmer 30B promotion covers
jobs started before ``2026-12-08T00:00:00-08:00``; after that, Muse runs need
``--allow-paid`` and train at the live rate shown on https://fireworks.ai/pricing.
Deployments and inference outside the run are billed separately.

Download the public prompt-routing example at runtime, without a Fireworks dataset::

    python -m examples.sft.example_datasets --example prompt-router

The Serverless Training API path is code-first and trains on your own chat JSONL.
It runs a short LoRA loop on the shared pool and compares base and tuned
snapshots on a held-out split through in-session sampling. ``prepare`` is local
and free: it validates the file, writes ``train.jsonl`` and ``holdout.jsonl`` to
the run directory, and prints one rendered example with its token count, so
inspect it before launching::

    python -m examples.sft.muse_glimmer_starter prepare --file data.jsonl  # prints a fresh run id
    python -m examples.sft.muse_glimmer_starter launch --surface serverless --file data.jsonl --run-id <same id>

The final summary prints the tuned adapter's sampler checkpoint, which
``create_sampling_client`` can load after the run ends; ``summary.json`` lists
it with the base one under ``sampler_checkpoints``. The ``starter-step-N``
checkpoints printed during training only resume a stopped run.

``cleanup --run-id <id>`` deletes the promoted model for that run.
``plan`` is read-only. ``launch`` creates billable-surface resources and should
run only after the user approves the printed plan. Run from ``training/`` with
``FIREWORKS_API_KEY`` exported or set in a gitignored ``.env``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shlex
import sys
import warnings
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path

# tinker imports pydantic.v1, which warns on Python 3.14; the warning is harmless here.
warnings.filterwarnings("ignore", message="Core Pydantic V1 functionality")

# Base model, tokenizer, renderer, and promoted-model prefix for each --model.
MODELS = {
    "muse-glimmer-30b": {
        "base_model": "accounts/fireworks/models/muse-glimmer-30b",
        "tokenizer": "meta-models/Muse-Glimmer-30B",
        "renderer": "muse_glimmer",
        "model_prefix": "muse-starter-sl",
        "display_name": "Muse Glimmer",
        "promotional": True,
    },
    "glm-5p3-flash": {
        "base_model": "accounts/fireworks/models/glm-5p3-flash",
        "tokenizer": "zai-org/GLM-5.3-Flash",
        "renderer": "glm53_flash",
        "model_prefix": "glm-starter-sl",
        "display_name": "GLM 5.3 Flash",
        "promotional": False,
    },
}
DEFAULT_MODEL = "muse-glimmer-30b"
BASE_MODEL = MODELS[DEFAULT_MODEL]["base_model"]
TOKENIZER_MODEL = MODELS[DEFAULT_MODEL]["tokenizer"]
RENDERER_NAME = MODELS[DEFAULT_MODEL]["renderer"]
# End of Dec 7 Pacific; DST ends Nov 1, so Dec 8 00:00 is PST (UTC-8).
PROMOTION_DEADLINE = datetime(2026, 12, 8, tzinfo=timezone(timedelta(hours=-8)))
PROMOTION_SOURCE = "https://docs.fireworks.ai/fine-tuning/models"
LORA_ALPHA = 32
LORA_TARGETS = {"train_mlp": True, "train_attn": True, "train_unembed": True}


def _load_dotenv() -> None:
    try:
        import dotenv
    except ImportError:
        path = Path.cwd() / ".env"
        if path.is_file():
            for line in path.read_text().splitlines():
                key, sep, value = line.strip().partition("=")
                if sep and key and not key.startswith("#"):
                    os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
        return
    dotenv.load_dotenv(dotenv.find_dotenv(usecwd=True), override=False)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def promotion_active(now: datetime | None = None, model: str = DEFAULT_MODEL) -> bool:
    """Whether ``model`` trains at the promotional $0 rate now."""
    return MODELS[model]["promotional"] and (now or _now()) < PROMOTION_DEADLINE


FREE_TIER_MODELS = frozenset({"glm-5p3-flash"})


def requested_training_tier() -> str | None:
    """``FIREWORKS_TRAINING_TIER`` as the SDK reads it for new runs (exact ``free`` or ``paid``)."""
    return os.environ.get("FIREWORKS_TRAINING_TIER") or None


def free_tier_requested(model: str) -> bool:
    """True when this run trains on the free tier: the variable is ``free`` and the model is covered."""
    return requested_training_tier() == "free" and model in FREE_TIER_MODELS


def training_tier_line(model: str) -> str:
    tier = requested_training_tier()
    if tier is None:
        return "paid (FIREWORKS_TRAINING_TIER unset)"
    if tier not in ("free", "paid"):
        return f"{tier!r} is not a tier (use free or paid): launch will fail; fix FIREWORKS_TRAINING_TIER"
    if tier == "free" and model not in FREE_TIER_MODELS:
        return f"free requested, but {model} is not on the free tier: launch will be refused; unset FIREWORKS_TRAINING_TIER"
    return tier


def training_cost_line(model: str, now: datetime | None = None) -> str:
    """How this run's training is billed, for the plan and the final summary."""
    if free_tier_requested(model):
        return "$0 (free tier)"
    if promotion_active(now, model=model):
        return "$0 (promotional)"
    return "paid at the live rate (https://fireworks.ai/pricing)"


def _connect():
    """Return a client bound to the key's account, and that account ID."""
    from fireworks import APIStatusError, Fireworks

    from training.utils.progress import error_advice

    if not os.environ.get("FIREWORKS_API_KEY"):
        sys.exit(
            "FIREWORKS_API_KEY is not set. Create a key at "
            "https://app.fireworks.ai/settings/users/api-keys, then run "
            "`read -s FIREWORKS_API_KEY && export FIREWORKS_API_KEY` in this terminal "
            "or add it to a gitignored .env. Never paste it into chat."
        )
    account = os.environ.get("FIREWORKS_ACCOUNT_ID")
    if not account:
        try:
            first = next(iter(Fireworks().accounts.list(page_size=1)), None)
        except APIStatusError as exc:
            # The first call to Fireworks; a bad key fails here, before the run page exists.
            sys.exit(f"Fireworks refused the request (HTTP {exc.status_code}). {error_advice(exc) or exc}")
        if first is None:
            sys.exit("Could not resolve the account for this API key; set FIREWORKS_ACCOUNT_ID.")
        account = first.name.split("/")[-1]
    return Fireworks(account_id=account, timeout=120), account


def _serverless_model_id(run_id: str, model: str = DEFAULT_MODEL) -> str:
    return f"{MODELS[model]['model_prefix']}-{run_id}"[:63].rstrip("-")


def cmd_plan(args: argparse.Namespace) -> int:
    _, account = _connect()
    active = promotion_active(model=args.model)
    plan: dict = {
        "account": account,
        "utc_now": _now().isoformat(timespec="seconds"),
        "promotion": (
            {
                "active": active,
                "deadline": PROMOTION_DEADLINE.isoformat(),
                "source": PROMOTION_SOURCE,
            }
            if MODELS[args.model]["promotional"]
            else {"active": False, "note": f"{args.model} has no starter promotion; see cost.training for its rate"}
        ),
        "base_model": MODELS[args.model]["base_model"],
        "method": "LoRA SFT",
        "run_id": args.run_id,
        "run_id_note": "pass --run-id to launch to use the planned model ID",
        "surface": args.surface,
    }
    plan.update(
        {
            "dataset": {
                "file": args.file or "required: pass --file <chat.jsonl>",
                "holdout_rows": args.n_eval,
                "train_rows": args.n_train or "all remaining rows",
            },
            "evaluation": "exact match (and per-key accuracy for JSON answers), base vs tuned, same holdout, "
            "in-session sampling",
            "parameters": {
                "lora_rank": args.lora_rank,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "max_seq_len": args.max_seq_len,
                "max_eval_tokens": args.max_eval_tokens,
                "seed": args.seed,
                "dcp_save_interval": args.dcp_save_interval,
                "lora_alpha": LORA_ALPHA,
                "lora_targets": LORA_TARGETS,
                "train_on": "last_assistant_turn",
                "loss": "cross_entropy",
                "optimizer": {
                    "beta1": 0.9,
                    "beta2": 0.999,
                    "eps": 1e-8,
                    "weight_decay": 0.0,
                    "grad_clip_norm": 1.0,
                },
                "emit_grad_norm_metrics": True,
            },
            "resources": {
                "promoted_model": (
                    None
                    if args.no_promote
                    else f"accounts/{account}/models/{_serverless_model_id(args.run_id, args.model)}"
                ),
                "note": (
                    "The session stays open until idle expiry."
                    if args.no_promote
                    else "The starter deletes the session after a successful promotion, Ctrl-C or an error. "
                    "Otherwise it expires when idle."
                ),
            },
        }
    )
    plan["cost"] = {
        "training": training_cost_line(args.model),
        "training_tier": training_tier_line(args.model),
        "excluded": (
            "full-parameter SFT, RL, DPO, Dedicated, deployment, inference outside the run"
            if promotion_active(model=args.model) and not free_tier_requested(args.model)
            else "deployment and inference outside the run, billed separately"
        ),
        "evaluation_sampling": (
            "$0 on the free tier"
            if free_tier_requested(args.model)
            else "a separate line at published per-token rates unless the account shows it covered"
        ),
    }
    print(json.dumps(plan, indent=2))
    return 0


def _validate_chat_jsonl(path: Path) -> tuple[int, list[str]]:
    """Return (row count, problems). Rows are never dropped or rewritten here."""
    problems, rows = [], 0
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        rows += 1
        try:
            msgs = json.loads(line)["messages"]
        except (ValueError, KeyError, TypeError):
            problems.append(f"line {n}: not a JSON object with messages")
            continue
        if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) for m in msgs):
            problems.append(f"line {n}: messages is not a non-empty list of objects")
            continue
        if msgs[-1].get("role") != "assistant" or not str(msgs[-1].get("content") or "").strip():
            problems.append(f"line {n}: last message is not a non-empty assistant reply")
    return rows, problems


def cmd_cleanup(args: argparse.Namespace) -> int:
    if not args.run_id:
        sys.exit("Pass the --run-id printed by launch.")
    import fireworks

    client, account = _connect()
    model_id = _serverless_model_id(args.run_id, args.model)
    name = f"accounts/{account}/models/{model_id}"
    try:
        client.models.delete(model_id)
    except fireworks.NotFoundError:
        print(f"skip model: {name} does not exist")
    except fireworks.APIStatusError as exc:
        print(f"FAILED to delete model {name}: HTTP {exc.status_code} {exc.message}", file=sys.stderr)
        return 1
    else:
        print(f"deleted model {name}")
    return 0


def _parse_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return {}
    try:
        obj = json.loads(text[start : end + 1])
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


def _messages(ex: dict, with_answer: bool) -> list[dict]:
    msgs = ex["messages"]
    return msgs if with_answer else msgs[:-1]


def _score(pred_text: str, gold_text: str) -> tuple[bool, dict[str, bool]]:
    """Exact match for one answer, plus per-key matches when the reference answer is a JSON object."""
    gold = _parse_json(gold_text)
    if not gold:
        return " ".join(pred_text.split()) == " ".join(gold_text.split()), {}
    pred = _parse_json(pred_text)
    fields = {k: k in pred and str(pred[k]).strip().lower() == str(v).strip().lower() for k, v in gold.items()}
    return all(fields.values()), fields


def _prepare(args: argparse.Namespace):
    """Split the user's chat JSONL into train and holdout in the run directory and render one example."""
    from training.renderer import TrainOnWhat, get_renderer
    from training.renderer.tokenizer import get_tokenizer

    if not args.file:
        sys.exit("Serverless Training runs on your own chat JSONL: pass --file <chat.jsonl>.")
    path = Path(args.file)
    count, problems = _validate_chat_jsonl(path)
    if problems:
        print(json.dumps({"rows": count, "problems": problems[:50]}, indent=2))
        sys.exit("Fix or remove these rows in a copy of the file (with the user's approval), then rerun.")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) <= args.n_eval:
        sys.exit(f"{len(rows)} rows is too few to hold out {args.n_eval}; lower --n-eval or add rows.")
    random.Random(args.seed).shuffle(rows)
    eval_ex = rows[: args.n_eval]
    train_ex = rows[args.n_eval :][: args.n_train] if args.n_train else rows[args.n_eval :]

    run_dir = Path(args.log_path or f"./muse_starter_logs/{args.run_id}")
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, split in (("train.jsonl", train_ex), ("holdout.jsonl", eval_ex)):
        with (run_dir / name).open("w") as f:
            for ex in split:
                f.write(json.dumps({"messages": _messages(ex, True)}) + "\n")

    tokenizer = get_tokenizer(MODELS[args.model]["tokenizer"])
    renderer = get_renderer(MODELS[args.model]["renderer"], tokenizer)
    model_input, weights = renderer.build_supervised_example(
        _messages(train_ex[0], True), train_on_what=TrainOnWhat.LAST_ASSISTANT_TURN
    )
    tokens = model_input.to_ints()
    report = {
        "run_dir": str(run_dir),
        "source": str(path),
        "train_rows": len(train_ex),
        "holdout_rows": len(eval_ex),
        "example_tokens": len(tokens),
        "example_trained_tokens": int(sum(1 for w in weights.tolist() if w > 0)),
        "max_seq_len": args.max_seq_len,
        "fits": len(tokens) <= args.max_seq_len,
        "example_rendered": tokenizer.decode(tokens),
    }
    return run_dir, train_ex, eval_ex, tokenizer, renderer, report


def _mcnemar(base: list[bool], tuned: list[bool]) -> dict:
    """Exact two-sided McNemar test on per-example exact match."""
    from math import comb

    only_tuned = sum(1 for b, t in zip(base, tuned) if t and not b)
    only_base = sum(1 for b, t in zip(base, tuned) if b and not t)
    n = only_tuned + only_base
    k = min(only_tuned, only_base)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"only_tuned_correct": only_tuned, "only_base_correct": only_base, "p_value": p}


def cmd_prepare(args: argparse.Namespace) -> int:
    report = _prepare(args)[-1]
    print(json.dumps(report, indent=2))
    return 0 if report["fits"] else 1


# Serverless runs save a resumable checkpoint (LoRA weights and optimizer state)
# every this many optimizer steps. LoRA state is small, and the default run is
# about 35 steps, so the recipes' 50-step default would never save one.
# These checkpoints only resume training: create_sampling_client cannot load
# them. The starter-base and starter-tuned sampler checkpoints are the ones to sample.
DCP_SAVE_INTERVAL = 20
CHECKPOINT_PREFIX = "starter-step-"
# What a serverless save returns: <account>/run-<32 hex>/starter-step-<N>.
_CHECKPOINT_REF = re.compile(
    r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?/run-[0-9a-f]{32}/" + CHECKPOINT_PREFIX + r"(\d+)(?:-[a-z0-9]+)*"
)
# What summary.json's sampler_checkpoints (the starter-base and starter-tuned paths) are for.
SAMPLER_CHECKPOINTS_NOTE = (
    "Pass base or tuned to create_sampling_client(model_path=...) on a serverless FiretitanServiceClient; "
    f"this works after the run ends (kept about 30 days). The {CHECKPOINT_PREFIX}N checkpoints only resume "
    "training (--init-from-checkpoint); create_sampling_client cannot load them."
)


class _Progress:
    """The last finished optimizer step and the newest resumable checkpoint."""

    def __init__(self, step: int = 0, checkpoint: str | None = None) -> None:
        self.step = step
        self.checkpoint = checkpoint
        self.checkpoint_step = step if checkpoint else 0


def _checkpoint_step(checkpoint: str) -> int:
    """Return the optimizer step a starter checkpoint reference was saved at."""
    match = _CHECKPOINT_REF.fullmatch(checkpoint.strip())
    if match is None:
        sys.exit(
            f"{checkpoint!r} is not a checkpoint reference this starter printed; pass the full "
            f"<account>/run-<id>/{CHECKPOINT_PREFIX}<N> reference to --init-from-checkpoint."
        )
    return int(match.group(1))


def _resume_command(args: argparse.Namespace, checkpoint: str) -> str:
    """Return the launch command that continues this run from ``checkpoint`` with the same settings."""
    parts = ["python", "-m", "examples.sft.muse_glimmer_starter", "launch", "--surface", "serverless"]
    for name in (
        "model",
        "run_id",
        "file",
        "log_path",
        "n_train",
        "n_eval",
        "seed",
        "epochs",
        "batch_size",
        "lora_rank",
        "learning_rate",
        "max_seq_len",
        "max_eval_tokens",
        "dcp_save_interval",
    ):
        value = getattr(args, name)
        if value is not None:
            parts += [f"--{name.replace('_', '-')}", str(value)]
    parts += [flag for flag in ("--allow-paid", "--no-promote") if getattr(args, flag[2:].replace("-", "_"))]
    command = shlex.join([*parts, "--init-from-checkpoint", checkpoint])
    # Keep the tier: a new shell without the variable would resume a free run as paid.
    tier = requested_training_tier()
    return f"FIREWORKS_TRAINING_TIER={shlex.quote(tier)} {command}" if tier else command


def _stopped_message(args: argparse.Namespace, progress: _Progress) -> str:
    """Explain how to continue a serverless run that stopped early."""
    if progress.checkpoint is None:
        cadence = f"every {args.dcp_save_interval} steps" if args.dcp_save_interval else "off"
        return (
            f"The run stopped after step {progress.step} without a checkpoint to resume from "
            f"(checkpoints: {cadence}); launch again to start over."
        )
    return (
        f"The run stopped after step {progress.step}. To continue from its step-{progress.checkpoint_step} "
        "checkpoint (kept for about 30 days; it resumes training only and cannot be sampled), run:"
        f"\n  {_resume_command(args, progress.checkpoint)}"
    )


def _sampling_lines(snapshots: dict[str, str]) -> list[str]:
    """Final summary lines that name the sampler checkpoints, not the resume-only ones."""
    return [
        "  Sample the tuned adapter (works after the run ends, kept about 30 days):",
        f'    create_sampling_client(model_path="{snapshots["tuned"]}")',
        f"  Base adapter for comparison: {snapshots['base']}. The {CHECKPOINT_PREFIX}N checkpoints only resume "
        "training (--init-from-checkpoint); create_sampling_client cannot load them.",
    ]


def _notify_nothing(_event: str, /, **_fields) -> None:
    pass


def _resume(training_client, checkpoint: str, progress: _Progress, log) -> None:
    """Load a checkpoint's weights and optimizer state, then save them again in this run's session.

    Saving it again means the resume point this run prints if it stops
    belongs to this run, like the checkpoints it saves itself.
    """
    try:
        training_client.load_state_with_optimizer(checkpoint).result()
    except Exception:
        print(
            f"Loading {checkpoint} failed. Check whether the checkpoint is still available, or "
            "launch again without --init-from-checkpoint to start over.",
            file=sys.stderr,
            flush=True,
        )
        # The trainer rejected it, so the stop message must not offer it again.
        progress.step, progress.checkpoint, progress.checkpoint_step = 0, None, 0
        raise
    progress.checkpoint = training_client.save_state(f"{CHECKPOINT_PREFIX}{progress.step}").result().path
    row = {"resumed_from": checkpoint, "step": progress.step, "checkpoint": progress.checkpoint}
    log.write(json.dumps(row) + "\n")
    print(f"Loaded {checkpoint}; continuing after step {progress.step}", flush=True)


def _train(training_client, datums: list, args: argparse.Namespace, log, progress: _Progress, notify=None) -> int:
    """Run every optimizer step after ``progress.step`` and return the run's step count.

    The batch order depends only on ``--seed``, so a resumed run replays it and
    skips the steps its checkpoint already holds. Every ``--dcp-save-interval``
    steps the run saves a resumable checkpoint and logs its reference.
    ``notify`` is a progress function (``training.utils.progress``) that gets
    each step's loss and each checkpoint.
    """
    from fireworks.training import sdk

    notify = notify or _notify_nothing
    adam = sdk.AdamParams(
        learning_rate=args.learning_rate, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0
    )
    rng = random.Random(args.seed)
    done = progress.step
    total_steps = args.epochs * len(range(0, len(datums), args.batch_size))
    notify("training_started", step=done + 1, total_steps=total_steps)
    step = 0
    for epoch in range(args.epochs):
        order = list(range(len(datums)))
        rng.shuffle(order)
        for start in range(0, len(order), args.batch_size):
            step += 1
            if step <= done:
                continue
            batch = [datums[i] for i in order[start : start + args.batch_size]]
            fb = training_client.forward_backward(batch, "cross_entropy").result()
            opt = training_client.optim_step(adam, emit_grad_norm_metrics=True).result()
            progress.step = step
            metrics = dict(getattr(fb, "metrics", None) or {})
            tokens = metrics.get("response_tokens") or metrics.get("num_loss_tokens") or 1.0
            loss = metrics.get("loss:sum", 0.0) / max(float(tokens), 1.0)
            grad = {k: v for k, v in (getattr(opt, "metrics", None) or {}).items() if "grad" in k}
            row = {"step": step, "epoch": epoch + 1, "loss": round(loss, 4), **grad}
            log.write(json.dumps(row) + "\n")
            notify("step_finished", step=step, total_steps=total_steps, epoch=epoch + 1, loss=loss, **grad)
            if args.dcp_save_interval > 0 and step % args.dcp_save_interval == 0:
                notify("checkpoint_saving", step=step)
                path = training_client.save_state(f"{CHECKPOINT_PREFIX}{step}").result().path
                progress.checkpoint, progress.checkpoint_step = path, step
                saved = {"step": step, "checkpoint": path}
                log.write(json.dumps(saved) + "\n")
                notify("checkpoint_saved", step=step, ref=path)
    return step


def cmd_launch_serverless(args: argparse.Namespace) -> int:
    if MODELS[args.model]["promotional"] and not promotion_active(model=args.model) and not args.allow_paid:
        sys.exit(
            "The Muse Glimmer promotion has ended. For a free run, use --model glm-5p3-flash with "
            "FIREWORKS_TRAINING_TIER=free. To train Muse Glimmer at the live rate, re-run with --allow-paid."
        )
    if args.dcp_save_interval < 0:
        sys.exit("--dcp-save-interval must be 0 (no checkpoints) or a positive number of steps.")
    progress = _Progress()
    if args.init_from_checkpoint:
        progress = _Progress(_checkpoint_step(args.init_from_checkpoint), args.init_from_checkpoint)
    _, account = _connect()
    # lazy: only launch needs the training SDK and renderer.
    from fireworks.training import sdk
    from fireworks.training.sdk import FiretitanServiceClient
    from training.renderer import TrainOnWhat, get_text_content
    from training.utils.progress import TerminalProgress, error_advice, error_label
    from training.utils.serverless import (
        close_serverless_session,
        create_serverless_lora_training_client,
        enable_serverless_supervised_409_retry,
        serverless_base_url,
    )

    run_dir, train_ex, eval_ex, tokenizer, renderer, _ = _prepare(args)
    messages = _messages

    def datum(ex: dict):
        model_input, weights = renderer.build_supervised_example(
            messages(ex, True), train_on_what=TrainOnWhat.LAST_ASSISTANT_TURN
        )
        tokens = [int(t) for t in model_input.to_ints()]
        w = [float(x) for x in weights.tolist()]
        if len(tokens) > args.max_seq_len:
            return "oversized"
        if len(tokens) < 2 or not any(x > 0 for x in w[1:]):
            return None
        return sdk.Datum(
            model_input=sdk.ModelInput.from_ints(tokens[:-1]),
            loss_fn_inputs={"target_tokens": tokens[1:], "weights": w[1:]},
        )

    rendered = [datum(ex) for ex in train_ex]
    oversized = [i for i, d in enumerate(rendered) if d == "oversized"]
    if oversized:
        sys.exit(
            f"{len(oversized)} train rows exceed --max-seq-len {args.max_seq_len} (row indices "
            f"{oversized[:20]}); raise --max-seq-len or remove them before launch."
        )
    datums = [d for d in rendered if d is not None]
    total_steps = args.epochs * len(range(0, len(datums), args.batch_size))
    if progress.step > total_steps:
        sys.exit(
            f"{args.init_from_checkpoint} was saved at step {progress.step}, past this run's {total_steps} steps; "
            "resume with the flags the run used."
        )
    sample = renderer.build_generation_prompt(messages(train_ex[0], False))
    print(
        f"rendered {len(datums)}/{len(train_ex)} train rows; holdout {len(eval_ex)} rows; "
        f"example prompt tokens={len(sample.to_ints())}",
        flush=True,
    )

    # Terminal status line, plus progress.jsonl and run.html in the run directory.
    display = TerminalProgress(
        evaluation_samples=len(eval_ex),
        accuracy_metric="eval/exact_match",
        accuracy_label="exact match",
        run_dir=run_dir,
        title=f"{MODELS[args.model]['display_name']} SFT · {args.run_id}",
    )
    display(
        "run_started",
        method="sft",
        base_model=MODELS[args.model]["base_model"],
        total_steps=total_steps,
        run_id=args.run_id,
        stop_hint="Ctrl-C stops the run and prints how to continue it.",
    )

    try:
        service = FiretitanServiceClient(
            api_key=os.environ["FIREWORKS_API_KEY"],
            base_url=serverless_base_url(os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai")),
        )
    except BaseException:
        display.close()
        raise

    def release_session() -> None:
        try:
            close_serverless_session(service)
        except Exception:
            print("Could not release the training slot. It may remain in use until idle expiry.", file=sys.stderr)

    # Every exit frees the account's run slot, except a finished run that promoted nothing.
    # Checkpoints outlive the session, so a printed resume command still works.
    keep_session = False

    def release_unless_kept() -> None:
        if not keep_session:
            release_session()

    with ExitStack() as stack:
        stack.callback(display.close)
        stack.callback(service.close)
        stack.callback(release_unless_kept)
        enable_serverless_supervised_409_retry(service)
        # Line-buffered, so each row is on disk as soon as it is written.
        log = stack.enter_context((run_dir / "metrics.jsonl").open("a", buffering=1))
        start_errors: list[str] = []

        def start_error(kind: str, message: str, exc: BaseException) -> None:
            start_errors.append(kind)
            display("error", kind=kind, message=message, detail=error_label(exc))

        try:
            with display.waiting(
                "Connecting to the training pool",
                hint="When the pool is full, the script keeps retrying until a slot frees up. Ctrl-C stops it.",
            ):
                training_client = create_serverless_lora_training_client(
                    service,
                    base_model=MODELS[args.model]["base_model"],
                    rank=args.lora_rank,
                    alpha=LORA_ALPHA,
                    on_error=start_error,
                    **LORA_TARGETS,
                )
        except BaseException as exc:
            interrupted = isinstance(exc, KeyboardInterrupt)
            if not (interrupted or start_errors):
                display(
                    "error",
                    kind="unexpected",
                    message=f"Could not start the training session ({error_label(exc)}).",
                    hint="The full error follows.",
                    advice=error_advice(exc),
                )
            display("stopped", reason="ctrl_c" if interrupted else "error", step=progress.step)
            raise
        display(
            "session_started",
            session=getattr(service, "training_session_id", None),
            run=getattr(training_client, "run_id", None),
        )
        params = sdk.SamplingParams(
            max_tokens=args.max_eval_tokens, temperature=0.0, stop=renderer.get_stop_sequences()
        )

        per_example: dict[str, list[bool]] = {}
        # Sampler checkpoint paths by label: what create_sampling_client loads, also after the run ends.
        snapshots: dict[str, str] = {}

        def evaluate(label: str, snapshot: str | None = None) -> dict:
            eval_step = progress.step if label == "tuned" else 0
            display("evaluation_started", step=eval_step, label=label)
            snapshot = snapshot or training_client.save_weights_for_sampler(f"starter-{label}").result().path
            snapshots[label] = snapshot
            sampler = service.create_sampling_client(model_path=snapshot, tokenizer=tokenizer)
            hits: dict[str, int] = {}
            seen: dict[str, int] = {}
            exact = 0
            correct: list[bool] = []
            hit_limit = 0
            preds = (run_dir / f"predictions_{label}.jsonl").open("w")
            prompt_tokens = sampled_tokens = 0
            try:
                prompts = [renderer.build_generation_prompt(messages(ex, False)) for ex in eval_ex]
                futures = [sampler.sample(prompt=pr, num_samples=1, sampling_params=params) for pr in prompts]
                for i, (ex, prompt, fut) in enumerate(zip(eval_ex, prompts, futures)):
                    res = fut.result() if hasattr(fut, "result") else fut
                    out_tokens = list(res.sequences[0].tokens)
                    prompt_tokens += len(prompt.to_ints())
                    sampled_tokens += len(out_tokens)
                    display("evaluation_rollout_finished", step=eval_step)
                    msg, termination = renderer.parse_response(out_tokens)
                    text = get_text_content(msg)
                    # Most renderers return a ParseTermination; GLM-5.x returns a plain "clean" bool.
                    truncated = not getattr(termination, "is_clean", termination)
                    hit_limit += truncated
                    gold = str(ex["messages"][-1].get("content") or "")
                    ok, fields = _score(text, gold)
                    exact += ok
                    correct.append(ok)
                    preds.write(
                        json.dumps(
                            {
                                "index": i,
                                "gold": gold[:2000],
                                "exact": ok,
                                "fields": fields,
                                "truncated": truncated,
                                "answer_text": text[:2000],
                            }
                        )
                        + "\n"
                    )
                    for f, hit in fields.items():
                        seen[f] = seen.get(f, 0) + 1
                        hits[f] = hits.get(f, 0) + hit
            finally:
                preds.close()
                close = getattr(sampler, "close", None)
                if close:
                    close()
            per_example[label] = correct
            n = len(eval_ex)
            result = {
                "label": label,
                "exact_match": exact / n,
                "unterminated": hit_limit,
                "prompt_tokens": prompt_tokens,
                "sampled_tokens": sampled_tokens,
                "field_accuracy": {f: hits[f] / seen[f] for f in seen},
            }
            log.write(json.dumps({"eval": result}) + "\n")
            metrics = {
                "eval/exact_match": result["exact_match"],
                "eval/unterminated": result["unterminated"],
                # For the run page's before-and-after table: "74 / 100 correct", answer length.
                "eval/examples": n,
                "eval/mean_answer_tokens": round(sampled_tokens / n, 1),
                **{f"eval/field/{k}": v for k, v in result["field_accuracy"].items()},
            }
            display("evaluation_finished", step=eval_step, label=label, metrics=metrics)
            return result

        try:
            # The base snapshot comes from the fresh adapter, so save it before loading a checkpoint.
            display("phase", name="Saving the base adapter for evaluation")
            base_snapshot = training_client.save_weights_for_sampler("starter-base").result().path
            if args.init_from_checkpoint:
                display("phase", name=f"Loading {args.init_from_checkpoint}")
                _resume(training_client, args.init_from_checkpoint, progress, log)
            base = evaluate("base", base_snapshot)
            step = _train(training_client, datums, args, log, progress, notify=display)
            tuned = evaluate("tuned")
            promoted = (
                None if args.no_promote else _promote_tuned(service, account, args.run_id, args.model, notify=display)
            )
        except BaseException as exc:
            if not isinstance(exc, KeyboardInterrupt):
                display(
                    "error",
                    kind="unexpected",
                    message=f"The run failed after step {progress.step} ({error_label(exc)}).",
                    hint="The full error follows.",
                    advice=error_advice(exc),
                )
            display(
                "stopped",
                reason="ctrl_c" if isinstance(exc, KeyboardInterrupt) else "error",
                step=progress.step,
                checkpoint=progress.checkpoint,
                message=_stopped_message(args, progress),
                # The page shows this command with a Copy button; the message ends with it too.
                resume_command=_resume_command(args, progress.checkpoint) if progress.checkpoint else None,
            )
            raise
        keep_session = not promoted
        summary = {
            "steps": step,
            "resumed_from": args.init_from_checkpoint,
            "sampler_checkpoints": {
                "base": snapshots["base"],
                "tuned": snapshots["tuned"],
                "note": SAMPLER_CHECKPOINTS_NOTE,
            },
            "base": base,
            "tuned": tuned,
            "promoted_model": promoted,
            "exact_match_delta": round(tuned["exact_match"] - base["exact_match"], 4),
            "paired": _mcnemar(per_example["base"], per_example["tuned"]),
            "session": getattr(service, "training_session_id", None),
            "log": str(run_dir),
        }
        prompt_tokens = base["prompt_tokens"] + tuned["prompt_tokens"]
        sampled_tokens = base["sampled_tokens"] + tuned["sampled_tokens"]
        summary["cost"] = {
            "training": training_cost_line(args.model),
            "evaluation_sampling": {
                "prompt_tokens": prompt_tokens,
                "sampled_tokens": sampled_tokens,
                "note": (
                    "$0 on the free tier"
                    if free_tier_requested(args.model)
                    else "billed separately from training at published per-token rates"
                ),
            },
        }
        attempt = " in this attempt" if args.init_from_checkpoint else ""
        if attempt:
            summary["cost"]["evaluation_sampling"]["note"] += "; this attempt only, earlier evals are in metrics.jsonl"
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        display.print_summary(
            {
                "steps": step,
                "promoted_model": promoted,
                "sampler_checkpoint": snapshots["tuned"],
                "training_session": summary["session"],
            },
            run_dir=run_dir,
        )
        paired = summary["paired"]
        display.note(
            f"  Exact match on {len(eval_ex)} held-out rows: base {base['exact_match']:.1%}, tuned "
            f"{tuned['exact_match']:.1%} (p = {paired['p_value']:.3g}); details in {run_dir / 'summary.json'}"
        )
        display.note(
            f"  Cost: training {summary['cost']['training']}; evaluation sampling{attempt} used {prompt_tokens} "
            f"prompt + {sampled_tokens} sampled tokens ({summary['cost']['evaluation_sampling']['note']})"
        )
        for line in _sampling_lines(snapshots):
            display.note(line)
    return 0


def _promote_tuned(service, account: str, run_id: str, model: str = DEFAULT_MODEL, notify=None) -> str | None:
    """Promote the tuned sampler checkpoint to a LoRA model, saying so first."""
    from fireworks.training.sdk import FireworksClient

    fw = FireworksClient(
        api_key=os.environ["FIREWORKS_API_KEY"],
        base_url=os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai"),
    )
    rows = [
        r
        for r in fw.list_training_session_checkpoints(service.training_session_name)
        if r.get("promotable") and "starter-tuned" in (r.get("checkpointName") or r.get("name") or "")
    ]
    if not rows:
        print("no promotable tuned checkpoint found; the adapter stays session-only", flush=True)
        return None
    notify = notify or _notify_nothing
    target = max(rows, key=lambda r: r.get("createTime", ""))
    model_id = _serverless_model_id(run_id, model)
    name = f"accounts/{account}/models/{model_id}"
    notify("promoting", model=name, checkpoint=target["name"])
    fw.promote_session_checkpoint(
        name=target["name"], output_model_id=model_id, base_model=MODELS[model]["base_model"]
    )
    notify("promoted", model=name, checkpoint=target["name"])
    return name


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("plan", "prepare", "launch", "cleanup"):
        s = sub.add_parser(name)
        s.add_argument("--surface", choices=("serverless",), default="serverless")
        s.add_argument(
            "--model",
            choices=tuple(MODELS),
            default=DEFAULT_MODEL,
            help="Base model to fine-tune. Use the same value for plan, prepare, launch, and cleanup.",
        )
        s.add_argument(
            "--run-id",
            default=None,
            help="Names the model and log directory. Plan, prepare, and launch generate a fresh ID when omitted.",
        )
        s.add_argument(
            "--file",
            default=None,
            help="Local chat JSONL used for training and the holdout split.",
        )
        s.add_argument("--lora-rank", type=int, default=8)
        s.add_argument("--epochs", type=int, default=1)
        s.add_argument("--learning-rate", type=float, default=1e-4)
        s.add_argument("--batch-size", type=int, default=16)
        s.add_argument("--max-seq-len", type=int, default=2048)
        s.add_argument("--max-eval-tokens", type=int, default=2048)
        s.add_argument("--n-train", type=int, default=None, help="Serverless: cap on train rows (default: all).")
        s.add_argument("--n-eval", type=int, default=40, help="Serverless: rows held out for base vs tuned.")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--log-path", default=None)
        s.add_argument("--allow-paid", action="store_true", help="Launch after the promotion ends.")
        s.add_argument(
            "--no-promote",
            action="store_true",
            help="Serverless: keep the tuned adapter session-only instead of promoting it to a model.",
        )
        s.add_argument(
            "--dcp-save-interval",
            type=int,
            default=DCP_SAVE_INTERVAL,
            help="Serverless: save a resumable checkpoint (LoRA weights and optimizer state) every N optimizer "
            "steps; 0 turns saving off. These resume a stopped run only; they cannot be sampled.",
        )
        s.add_argument(
            "--init-from-checkpoint",
            default=None,
            help=f"Serverless: continue a run from a {CHECKPOINT_PREFIX}N checkpoint reference it printed, with the "
            "run's other flags. Restores the weights and optimizer state and skips the steps already done.",
        )
    args = p.parse_args(argv)
    if args.run_id is None and args.command in ("plan", "prepare", "launch"):
        args.run_id = f"r{_now():%Y%m%d-%H%M%S}"
        if args.command != "plan" and args.file:
            print(f"run id: {args.run_id} (use the same ID for launch and cleanup)", file=sys.stderr)
    return args


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    args = parse_args(argv)
    if args.command == "plan":
        return cmd_plan(args)
    if args.command == "prepare":
        return cmd_prepare(args)
    if args.command == "cleanup":
        return cmd_cleanup(args)
    return cmd_launch_serverless(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        # The run already printed how to continue; a traceback would bury that line.
        sys.exit(130)
