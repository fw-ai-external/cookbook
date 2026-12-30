#!/usr/bin/env python3
"""DPO training loop with streaming rendering and batched training steps.

Optimisations:

  - **Streaming render**: preference rows are rendered to Datums on the fly
    inside DataLoader workers (PyTorch ``spawn``), so the orchestrator
    never holds the full tokenized dataset in RAM. Same machinery as
    ``sft_loop``; see fw-ai/cookbook#371.
  - **Per-batch reference scoring**: first-epoch batches are scored by the
    frozen reference and then submitted to the policy. Reference requests
    within the current batch can run concurrently.
  - **Append-only ref cache**: for multi-epoch runs, enriched pairs
    (datums + ref logprobs) are spilled to a tiny pickle log on disk so
    epochs 1+ stream them sequentially without re-running the reference
    forward. The log is sequential-only -- no random access, no offset
    table -- which is sufficient for "iterate front-to-back per epoch".
  - **Batched training steps**: submit both sides of all preference pairs in
    a step together, then apply the optimizer update.

Architecture:
    - Policy RLOR job:    forward_backward_custom + optim_step (trainable)
    - Reference client: frozen model for preference logprobs
    - Epoch 0: DataLoader → reference forward → policy train, one batch at a time
    - Epochs 1+: ref logprobs streamed from AppendOnlyPickleLog, no ref GPU

Usage:
    export FIREWORKS_API_KEY=...
    python -m recipes.dpo_loop
"""

from __future__ import annotations

import array
import asyncio
import functools
import logging
import os
import random
import signal
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, aclosing
from dataclasses import dataclass, field
from itertools import chain, islice
from typing import Any, AsyncIterator, Callable, Iterator, Literal, Sequence

import torch
from fireworks.training import sdk
from fireworks.training.sdk.training_spec import (
    LRSchedulerSpec,
    compute_lr,
    default_constant_schedule,
    normalize_lr_scheduler_spec,
)
from tqdm import tqdm
from training.model_defaults import resolve_tokenizer_model
from training.recipes.sft_loop import (
    CHECKPOINT_EVAL_MAX_EXAMPLES,
    CHECKPOINT_EVAL_METRIC_PREFIX,
    DEFAULT_EVAL_CARVE_RATIO,
    DEFAULT_MAX_EVAL_SEQS,
    compute_eval_carveout,
)
from training.utils import (
    DEFAULT_ADAM,
    NO_VALID_PREFERENCE_PAIRS_MESSAGE,
    AppendOnlyPickleLog,
    DatasetError,
    DeployConfig,
    GcsJsonlRenderDataset,
    JsonlRenderDataset,
    RawRowCursor,
    ReconnectableClient,
    TrainerConfig,
    WandBConfig,
    build_service_client,
    fileio,
    log_metrics,
    log_metrics_json,
    make_batch_dpo_loss_fn,
    make_render_dataloader,
    normalize_preference_row,
    populate_render_worker_state,
    read_api_extra_headers_env,
    render_preference_pair,
    resolve_renderer_snapshot,
    setup_wandb,
    validate_config,
    wandb_finish,
)
from training.utils.dataloader import CursorState
from training.utils.checkpoints import (
    TrainingCheckpoints,
    log_checkpoint_plan,
    resolve_checkpoint_cadence,
    timed_checkpoint_due,
    validate_warm_start_config,
)
from training.utils.dpo_reference import (
    read_reference_checkpoint,
    write_reference_checkpoint,
)
from training.utils.errors import UserConfigError
from training.utils.metrics import OPTIMIZER_DIAGNOSTIC_KEYS, optimizer_metrics
from training.utils.resource_autosizing import select_render_worker_count
from training.utils.rl.reference import SamplerReference
from training.utils.progress import ProgressFn, safe_progress, session_and_run
from training.utils.serverless import run_summary, setup_serverless_training, validate_training_tier
from training.utils.streaming import (
    RenderDrop,
    dataset_error_for_rendered_row,
    raise_rendered_dataset_errors,
)
from training.utils.termination import TerminatedBySignal, run_async_with_signals, run_in_thread
from training.utils.timer import flush_timing, timer
from training.utils.tokenizers import resolve_tokenizer_base_model

logger = logging.getLogger(__name__)

# Fixed seed for the length-grouped batch order. DPO builds the ref cache in
# producer order in epoch 0 and replays it in epochs 1+, and epoch-0 resume
# re-streams from the start, so the loader order MUST be reproducible. A
# constant seed keeps the grouped order deterministic across runs/resume while
# still de-correlating batch length from training step.
_DPO_LENGTH_GROUP_SEED = 0
# Held-out pairs and their reference logprobs stay in memory for the whole run.
MAX_EVAL_PAIRS = 1000
DATASET_LOADING_MODE_STAGE = "stage"
DATASET_LOADING_MODE_STREAM = "stream"
SUPPORTED_DATASET_LOADING_MODES = {
    DATASET_LOADING_MODE_STAGE,
    DATASET_LOADING_MODE_STREAM,
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class Config:
    log_path: str
    """Directory for checkpoints and logs. Required, no default."""

    base_model: str = "accounts/fireworks/models/qwen3-8b"
    dataset: str = ""
    """Path to the training dataset: a JSONL file or a directory of .jsonl shards."""
    dataset_loading_mode: str = DATASET_LOADING_MODE_STAGE
    """How to load ``dataset``. ``stage`` reads a local/staged JSONL path.
    ``stream`` reads plaintext ``gs://`` JSONL shards through bounded GCS range
    requests and avoids a full local payload copy."""
    tokenizer_model: str = ""  # HuggingFace model name for client-side tokenization
    tokenizer_revision: str = ""  # Optional HuggingFace revision for client-side tokenization
    tokenizer_trust_remote_code: bool | None = None
    """Reviewed remote-code policy; ``None`` retains legacy behavior."""
    renderer_name: str = ""
    renderer_name_is_resolved: bool = False
    """Whether ``renderer_name`` is a Managed Training materialized snapshot."""
    thinking_trace_history_mode: str = ""
    """Semantic effective mode (``interleaved``/``preserved``) for auditability."""

    beta: float = 0.1
    learning_rate: float = 1e-5
    weight_decay: float = DEFAULT_ADAM["weight_decay"]
    """Adam weight decay. Defaults to the shared cookbook Adam default."""
    lr_scheduler: LRSchedulerSpec = field(default_factory=default_constant_schedule)
    """Per-step LR scheduler spec for managed and local DPO runs."""

    epochs: int = 1
    batch_size: int = 4
    """Number of preference pairs per optimizer step. For managed (V2) jobs
    this is set from ``BaseTrainingConfig.batch_size_samples`` via the
    cookbook orchestrator."""
    max_seq_len: int | None = None
    max_pairs: int | None = None
    """Cap on *valid rendered pairs* after schema/length filtering."""
    serverless: bool = False
    """Use one pooled policy run and a frozen snapshot sampler for reference scoring."""
    close_session_on_exit: bool = False
    """Serverless only: close the training session at teardown, including on
    failure, to release its concurrent-run quota slot immediately. Leave off
    when a later process needs to resume from or promote this run's checkpoints."""
    training_tier: str | None = None
    """Serverless only: ``"free"`` or ``"paid"`` training tier of the run this
    recipe creates. Unset sends none, so ``FIREWORKS_TRAINING_TIER`` or the
    server default (paid) applies. Free supports GLM 5.3 Flash and Inkling 2
    Small, with one active free run per account per model."""
    lora_rank: int = 0
    lora_alpha: int | None = 32
    """LoRA alpha scaling factor. Ignored when ``lora_rank == 0``.

    Defaults to ``32`` to match Tinker and the Training API SDK client
    ``DEFAULT_LORA_ALPHA``. Override when you need a different scaling factor."""
    ref_cache_concurrency: int = 16
    """Max concurrent reference forward passes during cache warm-up."""
    ref_cache_batch_size: int = 1
    """Number of preference pairs per reference forward call during caching."""
    render_workers: int | None = None
    """Number of DataLoader workers for streaming render. ``None`` dynamically
    selects from the runtime CPU and memory budgets. <=1 = in-process."""

    group_by_length: bool = False
    """Compose each batch from similarly-sized preference pairs (bucket-then-
    shuffle on the whole-row byte-length proxy, which covers chosen+rejected)
    instead of file order. Cuts padding waste and, under context parallel, lets
    most batches run at a low CP degree. Bucket *order* is shuffled with a fixed
    seed so the ref-cache producer order stays deterministic and resumable.
    Keep off for base64-image multimodal data where byte length is a poor proxy.
    Batch count and resume/cursor semantics are unchanged."""

    length_group_factor: int = 50
    """Mega-batch multiplier for ``group_by_length``: a permutation is cut into
    windows of ``batch_size * length_group_factor`` that are sorted by length
    before chunking into batches. Larger -> tighter length homogeneity (less
    padding / lower CP) but weaker shuffling; smaller -> looser grouping."""

    step_timeout: int = 0
    """Timeout in seconds for forward_backward / optim_step calls.
    0 = use DEFAULT_TIMEOUT_S from training.utils.client."""

    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    deployment: DeployConfig = field(default_factory=DeployConfig)
    dcp_save_interval: int | None = None
    """Save DCP checkpoints every N steps. 0 disables. Unset (None) means 50,
    except in a LoRA run that also leaves ``checkpoint_interval_minutes``
    unset: that run uses the timed schedule."""
    sampler_save_interval: int = 0
    """Save promotable sampler checkpoints every N steps. 0 disables."""
    checkpoint_interval_minutes: float | None = None
    """When > 0, save a resumable + promotable checkpoint at every epoch end
    and every ``max(N minutes, estimated run time / 20)`` within an epoch, or
    every ``sampler_save_interval`` steps when that is set. With held-out
    pairs, every save point, including the final checkpoint, logs
    ``checkpoint_eval/*`` on the same first ``CHECKPOINT_EVAL_MAX_EXAMPLES``
    pairs. Rank checkpoints by ``checkpoint_eval/loss``, the held-out DPO loss
    (lower is better), as SFT does; accuracy, margin, chosen/rejected logprob
    and chosen logprob delta are logged for monitoring. Epoch ends also log the
    full-set ``eval/*``. Replaces ``dcp_save_interval``. 0 disables. Unset
    (None) means 30 in a LoRA run that also leaves ``dcp_save_interval``
    unset, and 0 otherwise."""
    evaluation_dataset: str = ""
    """Path to an explicit held-out preference dataset (JSONL file or directory
    of .jsonl shards). Only its first ``MAX_EVAL_PAIRS`` valid pairs are used.
    Mutually exclusive with ``eval_auto_carveout``."""
    eval_auto_carveout: bool = False
    """When True and no evaluation_dataset is provided, hold out a seeded random
    subset of training rows as the eval set."""
    eval_carve_ratio: float = DEFAULT_EVAL_CARVE_RATIO
    """Max fraction of training rows to use for eval carve-out."""
    max_eval_seqs: int = DEFAULT_MAX_EVAL_SEQS
    """Max number of preference pairs for eval carve-out."""
    seed: int = 0
    """Seed for eval carve-out membership, so a resumed run holds out the same rows."""
    wandb: WandBConfig = field(default_factory=lambda: WandBConfig(project="dpo-tinker"))
    strict_resume: bool = False
    """Fail instead of starting over when ``dataloader.json`` under ``log_path``
    holds committed recovery state the current trainer cannot resume. For
    supervised continuation (managed and customer-hosted jobs), where a fresh
    start would silently discard progress. Off by default: re-running a recipe
    with the same ``log_path`` and a new trainer starts fresh."""

    prefer_current_run_checkpoint: bool = False
    """Prefer this run's checkpoints over a previous-attempt reference on resume.
    Opt-in for managed continuation; explicit initialization otherwise wins."""

    init_from_checkpoint: str | None = None
    warm_start_from_adapter: str | None = None
    """Promoted PEFT model resource, ``accounts/<account>/models/<name>``.
    Initializes LoRA weights at training start (weights-only, fresh optimizer).
    Mutually exclusive with ``init_from_checkpoint``. Requires ``lora_rank > 0``."""
    output_model_id: str | None = None
    reference_checkpoint_file: str | None = None
    """Frozen reference recovery file; defaults to reference_checkpoint.json under log_path."""
    save_final_checkpoint: bool = True
    cleanup_on_exit: bool = True
    """Delete the trainer this run created once the run finishes. A run that
    stops on an error keeps a new trainer so it can resume with
    ``trainer.job_id``."""

    release_reference_after_cache: bool = True
    """Release SDK-owned separate references after reference logprobs are cached.

    Leave enabled for normal DPO runs to reduce GPU cost. Sequential live E2E
    runs may disable it together with
    ``trainer.cleanup_reference_on_close=False`` so a full-param reference
    trainer can be reused by later phases via ``TrainerConfig.reference_job_id``.
    """

    base_model_type: str = ""
    """Independent model-family context that can only restrict code loading."""

    grad_norm_metrics: Literal["off", "basic", "detailed"] = "basic"
    """Trainer-side gradient-norm metrics to request for each optimizer step."""


def _validate_dpo_beta(beta: float) -> None:
    if not 0 < beta < 0.5:
        raise ValueError("Config.beta must be > 0 and < 0.5")


# ---------------------------------------------------------------------------
# Per-worker render: tokenizer + renderer cached in module-level state
# ---------------------------------------------------------------------------


# Populated once per process: in the parent (for num_workers <= 1 fallback)
# and in each spawn worker via ``_init_pair_worker``. Mirrors sft_loop.py.
_pair_worker_state: dict = {}


def _init_pair_worker(
    tokenizer_model: str,
    renderer_name: str,
    max_seq_len: int,
    tokenizer_revision: str = "",
    tokenizer_trust_remote_code: bool | None = None,
    _worker_id: int | None = None,
    *,
    base_model: str | None = None,
) -> None:
    """DataLoader ``worker_init_fn`` for DPO preference-pair rendering.

    Module-level (so spawn workers can pickle it) and accepts
    ``_worker_id`` so it can be used as a DataLoader ``worker_init_fn``.
    """
    populate_render_worker_state(
        _pair_worker_state,
        tokenizer_model=tokenizer_model,
        tokenizer_revision=tokenizer_revision,
        tokenizer_trust_remote_code=tokenizer_trust_remote_code,
        renderer_name=renderer_name,
        max_seq_len=max_seq_len,
        renderer_name_is_resolved=True,
        base_model=base_model,
    )


def _render_pair_worker(row: dict[str, Any]) -> dict[str, Any] | DatasetError | RenderDrop:
    """Render one preference pair or report why its source row was left out."""
    pair = normalize_preference_row(row)
    if pair is None:
        return RenderDrop("unrecognized_schema")
    try:
        rendered = render_preference_pair(
            pair["chosen"],
            pair["rejected"],
            renderer=_pair_worker_state["renderer"],
            tokenizer=_pair_worker_state["tokenizer"],
            tools=pair.get("tools"),
        )
    except DatasetError as exc:
        return dataset_error_for_rendered_row(row, exc)
    if rendered is None:
        return RenderDrop("no_trainable_pair")
    max_seq_len = _pair_worker_state["max_seq_len"]
    if len(rendered.chosen_tokens) > max_seq_len or len(rendered.rejected_tokens) > max_seq_len:
        return RenderDrop("too_long")
    return {
        "chosen_tokens_len": len(rendered.chosen_tokens),
        "rejected_tokens_len": len(rendered.rejected_tokens),
        "response_start": rendered.response_start,
        "chosen_datum": rendered.chosen_datum,
        "rejected_datum": rendered.rejected_datum,
    }


# ---------------------------------------------------------------------------
# Reference forward
# ---------------------------------------------------------------------------


async def _ref_forward_batch(
    pairs: list[dict[str, Any]],
    reference: ReconnectableClient | SamplerReference,
    semaphore: asyncio.Semaphore,
    ref_batch_size: int,
) -> list[dict[str, Any]]:
    """Compute reference logprobs for *pairs*, sub-batched by *ref_batch_size*.

    Returns enriched pairs with ``ref_chosen`` / ``ref_rejected`` logprobs
    attached as :class:`array.array` of ``'f'`` (4 bytes/token vs 28+ for a
    Python ``list[float]``) — both ``torch.tensor`` and pickle handle them
    natively. Returned pairs preserve input order so multi-epoch ref-cache
    iteration keeps producer-order consistent with epoch 0.
    """
    sub_batches = [pairs[i : i + ref_batch_size] for i in range(0, len(pairs), ref_batch_size)]

    failed = False

    async def _process_sub_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal failed
        datums: list[sdk.Datum] = []
        for pair_data in batch:
            datums.append(pair_data["chosen_datum"])
            datums.append(pair_data["rejected_datum"])

        async with semaphore:
            if failed:
                return []
            try:
                fwd = await run_in_thread(reference.forward, datums, "cross_entropy")
                results: list[dict[str, Any]] = []
                for j, pair_data in enumerate(batch):
                    results.append(
                        {
                            "chosen_tokens_len": pair_data["chosen_tokens_len"],
                            "rejected_tokens_len": pair_data["rejected_tokens_len"],
                            "chosen_datum": pair_data["chosen_datum"],
                            "rejected_datum": pair_data["rejected_datum"],
                            "ref_chosen": array.array("f", fwd.loss_fn_outputs[2 * j]["logprobs"].data),
                            "ref_rejected": array.array("f", fwd.loss_fn_outputs[2 * j + 1]["logprobs"].data),
                            "response_start": pair_data["response_start"],
                        }
                    )
                return results
            except BaseException:
                failed = True
                raise

    batch_results = await asyncio.gather(*(_process_sub_batch(batch) for batch in sub_batches), return_exceptions=True)
    scored = []
    for batch in batch_results:
        if isinstance(batch, BaseException):
            raise batch
        scored.extend(batch)
    return scored


# ---------------------------------------------------------------------------
# Batched training loop
# ---------------------------------------------------------------------------


def _forward_backward_pairs(
    batch_pairs: list[dict[str, Any]],
    policy: ReconnectableClient,
    beta: float,
) -> Any:
    """Run forward_backward_custom on a batch of preference pairs.

    Arranges datums as [chosen_0, rejected_0, chosen_1, rejected_1, ...].
    """
    datums: list[sdk.Datum] = []
    ref_chosen_list: list[list[float]] = []
    ref_rejected_list: list[list[float]] = []
    response_starts: list[int] = []

    for cached in batch_pairs:
        datums.append(cached["chosen_datum"])
        datums.append(cached["rejected_datum"])
        ref_chosen_list.append(cached["ref_chosen"])
        ref_rejected_list.append(cached["ref_rejected"])
        response_starts.append(cached["response_start"])

    loss_fn = make_batch_dpo_loss_fn(
        ref_chosen_list,
        ref_rejected_list,
        response_starts,
        beta,
    )
    return policy.forward_backward_custom(datums, loss_fn)



def _normalize_dataset_loading_mode(mode: str) -> str:
    normalized = mode.strip().lower().replace("-", "_")
    if normalized not in SUPPORTED_DATASET_LOADING_MODES:
        raise DatasetError(f"Unsupported dataset_loading_mode {mode!r}; expected 'stage' or 'stream'.")
    return normalized


def _make_pair_dataset(
    cfg: Config,
    path: str | None = None,
) -> JsonlRenderDataset | GcsJsonlRenderDataset:
    path = cfg.dataset if path is None else path
    mode = _normalize_dataset_loading_mode(cfg.dataset_loading_mode)
    if mode == DATASET_LOADING_MODE_STAGE:
        return JsonlRenderDataset(path, _render_pair_worker)
    if not path.startswith("gs://"):
        raise DatasetError("dataset_loading_mode='stream' requires a gs:// dataset path; " f"got {path!r}.")
    if cfg.group_by_length:
        raise DatasetError("dataset_loading_mode='stream' does not support group_by_length yet.")
    return GcsJsonlRenderDataset(path, _render_pair_worker)


def _render_pairs_eagerly(
    ds: JsonlRenderDataset | GcsJsonlRenderDataset,
    max_pairs: int | None = None,
) -> list[dict[str, Any]]:
    """Render rows of ``ds`` in-process, dropping filtered rows, up to ``max_pairs`` pairs."""
    pairs: list[dict[str, Any]] = []
    for i in range(len(ds)):
        if max_pairs is not None and len(pairs) >= max_pairs:
            logger.warning("Eval set capped at the first %d valid pairs; ignoring rows from %d on", max_pairs, i)
            break
        item = ds[i]
        if item is None or isinstance(item, RenderDrop):
            continue
        raise_rendered_dataset_errors([item])
        pairs.append(item)
    return pairs


def _prepare_eval_pairs(
    cfg: Config,
    pair_dataset: JsonlRenderDataset | GcsJsonlRenderDataset,
) -> tuple[JsonlRenderDataset | GcsJsonlRenderDataset, list[dict[str, Any]]]:
    """Return the training dataset and the rendered held-out pairs.

    An explicit ``evaluation_dataset`` keeps its first ``MAX_EVAL_PAIRS`` valid
    pairs, which bounds memory. ``eval_auto_carveout`` removes a
    seeded random subset of training rows, so a resumed run holds out the same
    rows.
    """
    if cfg.evaluation_dataset and cfg.eval_auto_carveout:
        raise ValueError("only one of evaluation_dataset or eval_auto_carveout may be specified")
    if cfg.evaluation_dataset:
        eval_pairs = _render_pairs_eagerly(
            _make_pair_dataset(cfg, path=cfg.evaluation_dataset),
            max_pairs=MAX_EVAL_PAIRS,
        )
        logger.info("Loaded %d eval preference pairs from %s", len(eval_pairs), cfg.evaluation_dataset)
        return pair_dataset, eval_pairs
    if not cfg.eval_auto_carveout:
        return pair_dataset, []
    n = compute_eval_carveout(len(pair_dataset), cfg.eval_carve_ratio, cfg.max_eval_seqs)
    if n == 0:
        logger.warning("Dataset too small for auto carve-out, skipping eval")
        return pair_dataset, []
    shuffled_indices = list(range(len(pair_dataset)))
    random.Random(cfg.seed).shuffle(shuffled_indices)
    eval_index_set = set(shuffled_indices[:n])
    eval_pairs = _render_pairs_eagerly(pair_dataset.with_indices(shuffled_indices[:n]))
    training_dataset = pair_dataset.with_indices([i for i in range(len(pair_dataset)) if i not in eval_index_set])
    logger.info(
        "Auto carve-out: %d eval preference pairs, %d training rows (seed=%d)",
        len(eval_pairs),
        len(training_dataset),
        cfg.seed,
    )
    return training_dataset, eval_pairs


def run_eval(
    eval_pairs: Sequence[dict[str, Any]],
    policy: ReconnectableClient,
    beta: float,
    batch_size: int,
) -> dict[str, float] | None:
    """Forward-only DPO eval on held-out pairs with cached reference logprobs.

    Weights and optimizer state are untouched. Returns pair-weighted means of
    the DPO loss, preference accuracy, log-ratio margin (as ``train/margin``),
    summed response logprobs of the chosen and rejected completions, and the
    chosen logprob change versus the reference (negative means the chosen
    completion became less likely).
    """
    if not eval_pairs:
        return None
    totals = dict.fromkeys(
        ("loss", "accuracy", "margin", "chosen_logprob", "rejected_logprob", "chosen_logprob_delta"), 0.0
    )
    for start in range(0, len(eval_pairs), batch_size):
        batch = eval_pairs[start : start + batch_size]
        datums = [datum for pair in batch for datum in (pair["chosen_datum"], pair["rejected_datum"])]
        fwd = policy.forward(datums, "cross_entropy")
        logprobs = [torch.tensor(out["logprobs"].data, dtype=torch.float32) for out in fwd.loss_fn_outputs]
        loss_fn = make_batch_dpo_loss_fn(
            [pair["ref_chosen"] for pair in batch],
            [pair["ref_rejected"] for pair in batch],
            [pair["response_start"] for pair in batch],
            beta,
        )
        _, metrics = loss_fn(datums, logprobs)
        totals["loss"] += metrics["dpo_loss"] * len(batch)
        totals["accuracy"] += metrics["accuracy"] * len(batch)
        totals["margin"] += metrics["margin"] * len(batch)
        for i, pair in enumerate(batch):
            # Same response slice as the DPO loss: logprobs[j] predicts token j + 1.
            response_start = max(0, pair["response_start"] - 1)
            chosen_logprob = float(logprobs[2 * i][response_start:].sum())
            totals["chosen_logprob"] += chosen_logprob
            totals["rejected_logprob"] += float(logprobs[2 * i + 1][response_start:].sum())
            totals["chosen_logprob_delta"] += chosen_logprob - sum(pair["ref_chosen"][response_start:])
    return {name: total / len(eval_pairs) for name, total in totals.items()}


async def _train_loop(
    pair_dataset: JsonlRenderDataset | GcsJsonlRenderDataset,
    ref_cache_log: AppendOnlyPickleLog | None,
    reference: ReconnectableClient | SamplerReference,
    policy: ReconnectableClient,
    adam_params: sdk.AdamParams,
    cfg: Config,
    step_offset: int,
    *,
    cursor: RawRowCursor,
    legacy_batches: int = 0,
    ckpt: TrainingCheckpoints | None = None,
    worker_init_fn: Callable[[int], None] | None = None,
    on_ref_done: Callable[[], None] | None = None,
    overlap_reference: bool = False,
    training_shape_id: str | None = None,
    eval_pairs: Sequence[dict[str, Any]] = (),
    notify: ProgressFn | None = None,
) -> int:
    """Render, score and train one batch at a time.

    Held-out pairs already carry reference logprobs. For multi-epoch runs,
    save the scored pairs in source order for later streaming from disk.
    """
    progress_on = notify is not None
    notify = safe_progress(notify)
    multi_epoch = cfg.epochs > 1
    if multi_epoch and ref_cache_log is None:
        raise ValueError("ref_cache_log is required when cfg.epochs > 1")

    batch_size = cfg.batch_size
    num_workers = (
        cfg.render_workers
        if cfg.render_workers is not None
        else select_render_worker_count(available_parallel_tasks=len(pair_dataset))
    )
    step = step_offset
    resume_consumed = cursor.value
    replay_steps_seen = 0
    rough_pairs_per_epoch = min(len(pair_dataset), cfg.max_pairs) if cfg.max_pairs is not None else len(pair_dataset)
    schedule_offset = None
    total_steps = ((rough_pairs_per_epoch + batch_size - 1) // batch_size) * cfg.epochs
    lr_scheduler = normalize_lr_scheduler_spec(cfg.lr_scheduler)
    total_raw_rows = len(pair_dataset)
    raw_rows_consumed = 0
    dropped_rows: Counter[str] = Counter()
    pairs_per_epoch = 0

    adam_kwargs = adam_params.model_dump()
    adam_kwargs.pop("learning_rate", None)
    sem = asyncio.Semaphore(cfg.ref_cache_concurrency)

    cadence = resolve_checkpoint_cadence(
        dcp_save_interval=cfg.dcp_save_interval,
        checkpoint_interval_minutes=cfg.checkpoint_interval_minutes,
        lora_rank=cfg.lora_rank,
    )
    log_checkpoint_plan(
        cadence,
        sampler_save_interval=cfg.sampler_save_interval,
        save_final_checkpoint=cfg.save_final_checkpoint,
        output_model_id=cfg.output_model_id,
    )
    schedule_on = cadence.schedule_on
    dcp_save_interval = cadence.dcp_save_interval
    sampler_save_interval = 0 if schedule_on else cfg.sampler_save_interval
    checkpoint_eval_pairs = eval_pairs[:CHECKPOINT_EVAL_MAX_EXAMPLES]
    schedule_started_at = time.monotonic()
    last_save_at = schedule_started_at
    last_save_step = step_offset
    last_data_consumed = cursor.value

    def _eval_and_record(
        pairs: Sequence[dict[str, Any]], metric_prefixes: tuple[str, ...] = ("eval",)
    ) -> dict[str, float] | None:
        try:
            metrics = run_eval(pairs, policy, cfg.beta, batch_size)
        except Exception as e:
            logger.warning("Eval failed at step %d, continuing: %s", step, e)
            return {"failed": True}
        if metrics is None:
            return None
        logger.info(
            "[Eval] Step %d (%d pairs) | Loss: %.4f | Acc: %.1f%% | Margin: %+.4f",
            step,
            len(pairs),
            metrics["loss"],
            metrics["accuracy"] * 100,
            metrics["margin"],
        )
        recorded = {f"{prefix}/{name}": value for prefix in metric_prefixes for name, value in metrics.items()}
        log_metrics_json(step, **{key.replace("/", "_"): value for key, value in recorded.items()})
        log_metrics(recorded, step=step)
        return metrics

    async def _evaluate(pairs: Sequence[dict[str, Any]], metric_prefixes: tuple[str, ...] = ("eval",)) -> None:
        """Evaluate on a worker thread and report it from the event loop.

        Only the full held-out set is reported; a checkpoint-ranking subset is not.
        """
        reported = "eval" in metric_prefixes
        if reported:
            notify("evaluation_started", step=step)
        metrics = await run_in_thread(_eval_and_record, pairs, metric_prefixes)
        if reported:
            notify(
                "evaluation_finished", step=step, metrics={f"eval/{name}": value for name, value in (metrics or {}).items()}
            )

    async def _save_checkpoint(**kwargs: Any) -> None:
        notify("checkpoint_saving", step=step)
        ref = await run_in_thread(ckpt.save, f"step-{step}", **kwargs)
        notify("checkpoint_saved", step=step, ref=ref)

    async def _save_scheduled_checkpoint() -> None:
        nonlocal last_save_at, last_save_step
        with timer("checkpoint_save"):
            await _save_checkpoint(resumable=True, promotable=True, data_consumed=last_data_consumed)
        last_save_at = time.monotonic()
        last_save_step = step

    async def _end_epoch(epoch: int, epoch_start_step: int) -> None:
        if step == epoch_start_step:
            return  # nothing was trained in this epoch on this attempt
        # checkpoint_eval/* is logged only at a step that gets a checkpoint: an
        # epoch-end save below, or the caller's final checkpoint. A step already
        # saved (and scored) by a save point is not scored again.
        final_saved_by_caller = epoch == cfg.epochs - 1 and cfg.save_final_checkpoint
        save_here = schedule_on and not final_saved_by_caller and step > last_save_step
        needs_checkpoint_eval = (save_here or final_saved_by_caller) and step > last_save_step
        if eval_pairs and needs_checkpoint_eval and len(eval_pairs) <= CHECKPOINT_EVAL_MAX_EXAMPLES:
            await _evaluate(eval_pairs, ("eval", CHECKPOINT_EVAL_METRIC_PREFIX))
        elif eval_pairs:
            await _evaluate(eval_pairs)
            if needs_checkpoint_eval:
                await _evaluate(checkpoint_eval_pairs, (CHECKPOINT_EVAL_METRIC_PREFIX,))
        if save_here:
            await _save_scheduled_checkpoint()

    async def _run_train_step(
        epoch: int,
        step_pairs: list[dict[str, Any]],
        *,
        data_consumed: int,
    ) -> None:
        nonlocal step, last_data_consumed
        step_t0 = time.monotonic()
        lengths = [pair[key] - 1 for pair in step_pairs for key in ("chosen_tokens_len", "rejected_tokens_len")]
        step_tokens = sum(lengths) + len(lengths)
        batch_metrics = {
            "epoch": epoch + 1,
            "batch_pairs": len(step_pairs),
            "seq_len_mean": sum(lengths) / len(lengths),
            "seq_len_max": max(lengths),
        }
        # Epoch 0: ref model processed these same sequences; epochs 1+ use cached ref logprobs.
        ref_tokens = step_tokens if epoch == 0 else 0
        total_tokens = step_tokens + ref_tokens

        with timer("fwd_bwd"):
            fwd_bwd_result = await run_in_thread(_forward_backward_pairs, step_pairs, policy, cfg.beta)
        step_lr = compute_lr(
            lr_scheduler,
            step=step + 1,
            base_lr=cfg.learning_rate,
            total_steps=total_steps,
        )
        step_adam_params = sdk.AdamParams(learning_rate=step_lr, **adam_kwargs)
        optim_result = await run_in_thread(
            policy.optim_step, step_adam_params, emit_grad_norm_metrics=cfg.grad_norm_metrics
        )
        if ckpt is not None:
            ckpt.last_optimizer_result = optim_result
        step += 1
        last_data_consumed = data_consumed

        step_metrics: dict[str, Any] = {}
        if optim_result and hasattr(optim_result, "metrics") and optim_result.metrics:
            for k, v in optim_result.metrics.items():
                if k.partition(":")[0] not in OPTIMIZER_DIAGNOSTIC_KEYS:
                    step_metrics[f"train/{k}"] = v
        optim_metrics = optimizer_metrics(optim_result)
        step_metrics.update(optim_metrics)
        step_metrics.update({f"train/{name}": value for name, value in batch_metrics.items()})

        dcp_due = dcp_save_interval > 0 and step % dcp_save_interval == 0
        sampler_due = sampler_save_interval > 0 and step % sampler_save_interval == 0
        if dcp_due or sampler_due:
            with timer("checkpoint_save"):
                logger.info(
                    "Saving intermediate checkpoint at step %d (dcp=%s, sampler=%s)",
                    step,
                    dcp_due,
                    sampler_due,
                )
                await _save_checkpoint(resumable=dcp_due, promotable=sampler_due, data_consumed=last_data_consumed)
        if schedule_on and cfg.sampler_save_interval > 0:
            save_point_due = step % cfg.sampler_save_interval == 0
        else:
            now = time.monotonic()
            save_point_due = timed_checkpoint_due(
                min_interval_s=cadence.checkpoint_interval_minutes * 60,
                since_last_save_s=now - last_save_at,
                elapsed_s=now - schedule_started_at,
                steps_done=step - step_offset,
                total_steps=total_steps - step_offset,
            )
        if save_point_due:
            if checkpoint_eval_pairs:
                await _evaluate(checkpoint_eval_pairs, (CHECKPOINT_EVAL_METRIC_PREFIX,))
            await _save_scheduled_checkpoint()

        step_elapsed = time.monotonic() - step_t0
        tokens_per_sec = step_tokens / step_elapsed if step_elapsed > 0 else 0.0
        step_metrics.update(flush_timing())

        fwd_metrics = fwd_bwd_result.metrics
        avg_loss = fwd_metrics["dpo_loss"]
        avg_margin = fwd_metrics["margin"]
        avg_acc = fwd_metrics["accuracy"]
        logger.info(
            "Step %d/%d | Loss: %.4f | Margin: %+.4f | Acc: %.1f%% | " "policy=%d ref=%d tok | %.1f tok/s (%.1fs)",
            step,
            total_steps,
            avg_loss,
            avg_margin,
            avg_acc * 100,
            step_tokens,
            ref_tokens,
            tokens_per_sec,
            step_elapsed,
        )
        current_lr = step_lr
        log_metrics_json(
            step,
            dpo_loss=avg_loss,
            margin=avg_margin,
            accuracy=avg_acc,
            tokens_per_sec=tokens_per_sec,
            lr=current_lr,
            **batch_metrics,
            **{name.removeprefix("train/"): value for name, value in optim_metrics.items() if name.startswith("train/grad_norm")},
        )
        step_metrics.update(
            {
                "train/step": step,
                "train/dpo_loss": avg_loss,
                "train/loss": avg_loss,
                "train/margin": avg_margin,
                "train/accuracy": avg_acc,
                "train/tokens_per_sec": tokens_per_sec,
                "train/step_time_sec": step_elapsed,
                "train/step_tokens": step_tokens,
                "train/ref_tokens": ref_tokens,
                "train/total_tokens": total_tokens,
            }
        )
        step_metrics["train/lr"] = current_lr
        log_metrics(step_metrics, step=step)
        notify(
            "step_finished",
            step=step,
            total_steps=total_steps,
            loss=avg_loss,
            grad_norm=optim_metrics.get("train/grad_norm"),
        )

    # -- Epoch 0: stream render → ref forward → training -----------------------

    # A progress display replaces the bar; both would draw on stderr.
    pbar = tqdm(total=total_steps, initial=step_offset, desc="DPO training", unit="step", disable=progress_on)
    notify("training_started", step=step_offset + 1, total_steps=total_steps)
    # Default path: stable file order (shuffle=False) so the ref cache producer
    # order is reproducible. Length-grouped path: bucket by the byte-length
    # proxy and shuffle batch *order* with a FIXED seed -- still fully
    # deterministic (so ref-cache replay + epoch-0 resume stay valid) but
    # length is de-correlated from training step instead of file order.
    group_by_length = cfg.group_by_length
    loader_generator = torch.Generator().manual_seed(_DPO_LENGTH_GROUP_SEED) if group_by_length else None
    loader = make_render_dataloader(
        pair_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=group_by_length,  # grouped path uses seeded shuffle; else file order
        generator=loader_generator,
        worker_init_fn=worker_init_fn,
        group_by_length=group_by_length,
        length_group_factor=cfg.length_group_factor,
        sizes=pair_dataset.approx_row_sizes() if group_by_length else None,
        preserve_drops=True,
    )

    def _untrained(data_consumed: int) -> bool:
        nonlocal replay_steps_seen, schedule_offset, total_steps
        replay_steps_seen += 1
        if data_consumed <= resume_consumed or replay_steps_seen <= legacy_batches:
            return False
        if schedule_offset is None:
            # The optimizer counter can already include updates from an earlier
            # dataset. Count skipped rendered batches to recover the offset
            # also on subsequent resumes from a cursor written by this run.
            schedule_offset = max(0, step_offset - (replay_steps_seen - 1))
            total_steps += schedule_offset
        return True

    async def _train_batch(epoch: int, pairs: list[dict[str, Any]], data_consumed: int) -> None:
        await _run_train_step(epoch, pairs, data_consumed=data_consumed)
        cursor.resume(data_consumed)
        pbar.update(1)

    loader_iter = iter(loader)

    async def _first_epoch() -> AsyncIterator[tuple[list[dict[str, Any]], int]]:
        def _chunks() -> Iterator[tuple[list[dict[str, Any]], int]]:
            nonlocal raw_rows_consumed, pairs_per_epoch
            pending: list[dict[str, Any]] = []
            for pair in chain.from_iterable(loader_iter):
                if isinstance(pair, DatasetError):
                    raise pair
                raw_rows_consumed += 1
                if pair is None or isinstance(pair, RenderDrop):
                    dropped_rows[pair.reason if isinstance(pair, RenderDrop) else "filtered"] += 1
                    continue
                if cfg.max_pairs is not None and pairs_per_epoch >= cfg.max_pairs:
                    break
                pairs_per_epoch += 1
                pending.append(pair)
                if len(pending) == batch_size:
                    yield pending, raw_rows_consumed
                    pending = []
                if pairs_per_epoch == cfg.max_pairs:
                    break
            if pending:
                # The capped tail consumes the remainder of the rendered batch.
                # Keeping this boundary also supports older checkpoint offsets.
                raw_rows_consumed = min(
                    ((raw_rows_consumed + batch_size - 1) // batch_size) * batch_size, total_raw_rows
                )
                yield pending, raw_rows_consumed

        chunks = _chunks()
        while (batch := await run_in_thread(next, chunks, None)) is not None:
            chunk, data_consumed = batch
            untrained = _untrained(data_consumed)
            if not untrained and not multi_epoch:
                continue
            scored = await _ref_forward_batch(chunk, reference, sem, cfg.ref_cache_batch_size)
            if multi_epoch:
                for pair in scored:
                    ref_cache_log.append({**pair, "_raw_data_consumed": data_consumed})
            if untrained:
                yield scored, data_consumed

    async with aclosing(_first_epoch()) as batches:
        batch = await anext(batches, None)
        while batch is not None:
            next_batch = asyncio.create_task(anext(batches, None)) if overlap_reference else None
            try:
                await _train_batch(0, *batch)
            except BaseException:
                # Stop queued scoring and join any reference RPC already submitted.
                if next_batch is not None:
                    next_batch.cancel()
                    await asyncio.gather(next_batch, return_exceptions=True)
                raise
            batch = await next_batch if next_batch is not None else await anext(batches, None)
    cursor.resume(max(resume_consumed, raw_rows_consumed))
    if on_ref_done is not None:
        await run_in_thread(on_ref_done)

    if dropped_rows:
        logger.info("Training rows left out by reason: %s", dict(dropped_rows))
        log_metrics({f"data/dropped_rows/{reason}": count for reason, count in dropped_rows.items()}, step=step)
    if pairs_per_epoch == 0:
        raise DatasetError(NO_VALID_PREFERENCE_PAIRS_MESSAGE)

    total_steps = (schedule_offset or 0) + ((pairs_per_epoch + batch_size - 1) // batch_size) * cfg.epochs
    pbar.total = total_steps
    pbar.refresh()
    await _end_epoch(0, epoch_start_step=step_offset)

    # -- Epochs 1+: stream cached ref logprobs from disk -----------------------

    if multi_epoch:
        ref_cache_log.close_write()
        logger.info(
            "Ref cache built: %d pairs / %.1f GiB on disk",
            len(ref_cache_log),
            ref_cache_log.disk_size_bytes() / 1024**3,
        )
        for epoch in range(1, cfg.epochs):
            epoch_start_step = step
            cached = iter(ref_cache_log)
            while chunk := list(islice(cached, batch_size)):
                data_consumed = epoch * total_raw_rows + chunk[-1]["_raw_data_consumed"]
                if _untrained(data_consumed):
                    await _train_batch(epoch, chunk, data_consumed)
            # The cache holds only valid pairs, including when the source ends in drops.
            cursor.resume(max(cursor.value, (epoch + 1) * total_raw_rows))
            await _end_epoch(epoch, epoch_start_step=epoch_start_step)

    pbar.close()
    if replay_steps_seen < legacy_batches:
        raise DatasetError("Checkpoint optimizer step exceeds the available rendered batches.")
    return step


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(
    config: Config,
    *,
    progress_fn: ProgressFn | None = None,
):
    """Train ``config``.

    ``progress_fn(event, **fields)``, when given, receives the run's milestones
    (session, steps, evaluations, checkpoints, promotion), for example a
    :class:`~training.utils.progress.TerminalProgress`. It is disabled with one
    warning if it raises, and never stops training.
    """
    cfg = config
    run_started_at = time.monotonic()
    notify = safe_progress(progress_fn)
    _validate_dpo_beta(cfg.beta)
    if cfg.grad_norm_metrics not in {"off", "basic", "detailed"}:
        raise ValueError("grad_norm_metrics must be 'off', 'basic', or 'detailed'.")
    if cfg.serverless and cfg.warm_start_from_adapter:
        raise ValueError("serverless DPO does not support warm starts")
    validate_training_tier(serverless=cfg.serverless, training_tier=cfg.training_tier)
    # Internal shape validation can request a resumable-only live handoff
    # without expanding the public cookbook/control-plane Config contract.
    final_checkpoint_promotable = getattr(cfg, "_save_final_checkpoint_promotable", True)
    if cfg.output_model_id and not (cfg.save_final_checkpoint and final_checkpoint_promotable):
        raise ValueError(
            "output_model_id requires save_final_checkpoint=True and " "save_final_checkpoint_promotable=True"
        )

    def _signal_handler(signum, frame):
        name = signal.Signals(signum).name
        logger.warning("Received %s — raising SystemExit for cleanup", name)
        raise TerminatedBySignal(name)

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    validate_config(
        cfg.base_model,
        cfg.dataset,
        deploy=cfg.deployment,
        output_model_id=cfg.output_model_id,
    )
    validate_warm_start_config(
        warm_start_from_adapter=cfg.warm_start_from_adapter,
        init_from_checkpoint=cfg.init_from_checkpoint,
        lora_rank=cfg.lora_rank,
    )
    cfg.tokenizer_model = resolve_tokenizer_model(cfg.base_model, cfg.tokenizer_model)
    # Resolve a direct request or reuse the persisted concrete renderer before
    # provisioning either GPU service. Chosen and rejected are then rendered by
    # the same concrete renderer in every worker.
    resolved_renderer_name = resolve_renderer_snapshot(
        tokenizer_model=cfg.tokenizer_model,
        renderer_name=cfg.renderer_name,
        thinking_trace_history_mode=cfg.thinking_trace_history_mode,
        renderer_name_is_resolved=cfg.renderer_name_is_resolved,
    )

    lr_scheduler = normalize_lr_scheduler_spec(cfg.lr_scheduler)
    cfg.lr_scheduler = lr_scheduler
    logger.info("Learning rate: peak=%g; scheduler=%s", cfg.learning_rate, lr_scheduler.model_dump())
    setup_wandb(
        cfg.wandb,
        {
            "beta": cfg.beta,
            "lr": cfg.learning_rate,
            "lr_schedule": lr_scheduler.type,
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
        },
    )

    # -- SDK-managed Tinker clients ----------------------------------------

    api_key = os.environ["FIREWORKS_API_KEY"]
    base_url = os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai")
    additional_headers = read_api_extra_headers_env()

    with ExitStack() as stack:
        if cfg.serverless:
            notify("session_starting", base_model=cfg.base_model)
            service, policy, ckpt, policy_job_id, max_seq_len = setup_serverless_training(
                cfg,
                api_key=api_key,
                base_url=base_url,
                additional_headers=additional_headers,
                stack=stack,
                close_session_on_exit=cfg.close_session_on_exit,
            )
            stack.callback(service.close)
            session, run = session_and_run(service, policy)
            notify("session_started", session=session, run=run)
            # Snapshot before the first update: fresh LoRA has zero adapter effect.
            # A resumed job reuses the reference recorded on the previous attempt
            # so policy restoration cannot become the frozen reference.
            reference_file = cfg.reference_checkpoint_file or fileio.join(cfg.log_path, "reference_checkpoint.json")
            reference_path = read_reference_checkpoint(reference_file)
            if not reference_path and cfg.init_from_checkpoint:
                raise UserConfigError("serverless DPO resume requires the persisted frozen reference")
            if not reference_path:
                reference_path = policy.save_weights_for_sampler("dpo-reference").path
            if not reference_path:
                raise RuntimeError("reference snapshot returned no path")
            sampler = service.create_sampling_client(model_path=reference_path)
            stack.callback(sampler.close)
            reference = SamplerReference(sampler, timeout=cfg.step_timeout or 3600)
            reference_job_id = None
            write_reference_checkpoint(reference_file, reference_path)
            logger.info("Frozen DPO reference snapshot: %s", reference_path)
        else:
            service = build_service_client(
                api_key=api_key,
                base_url=base_url,
                additional_headers=additional_headers,
                base_model=cfg.base_model,
                tokenizer_model=cfg.tokenizer_model,
                base_model_type=cfg.base_model_type,
                max_lora_rank=cfg.lora_rank,
                max_context_length=cfg.max_seq_len,
                learning_rate=cfg.learning_rate,
                trainer=cfg.trainer,
                reference_required=True,
                cleanup_trainer_on_close=cfg.cleanup_on_exit,
                exit_stack=stack,
                log_path=cfg.log_path,
            )
            training_client = service.create_training_client(
                cfg.base_model,
                lora_rank=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
            )
            policy_job_id = service.trainer_job_id
            max_seq_len = service.max_context_length

            policy = ReconnectableClient.from_training_client(
                training_client,
                base_model=cfg.base_model,
                lora_rank=cfg.lora_rank,
                job_id=policy_job_id,
                default_timeout=cfg.step_timeout or 3600,
                service=service,
            )
            # DPO always needs a reference. The SDK owns the shared-vs-separate
            # decision: LoRA without an explicit reference shape reuses the policy
            # session; full-param (or an explicit reference_training_shape_id)
            # provisions a separate frozen reference trainer that `service` owns.
            # Backend trainer creation selects a LoRA-capable shape unless
            # cfg.trainer.reference_training_shape_id pins a LoRA-capable shape.
            reference = ReconnectableClient.from_training_client(
                service.create_reference_client(policy_client=training_client),
                base_model=cfg.base_model,
                lora_rank=0,
                job_id=service.reference_client_job_id,
                default_timeout=cfg.step_timeout or 3600,
                service=service,
                base_only=True,
            )
            reference_job_id = service.reference_trainer_job_id

            ckpt = TrainingCheckpoints(
                policy,
                service,
                trainer_id=policy_job_id,
                log_path=cfg.log_path,
                lora_rank=cfg.lora_rank,
            )

        resume_info = ckpt.resume(
            init_from_checkpoint=cfg.init_from_checkpoint,
            warm_start_from_adapter=cfg.warm_start_from_adapter,
            prefer_current_run=cfg.prefer_current_run_checkpoint,
            strict_resume=cfg.strict_resume,
            validate_cursor=CursorState.require_contiguous,
        )
        step_offset = resume_info.step if resume_info else 0
        log_metrics({"train/step": step_offset}, step=step_offset)
        adam_kwargs = dict(DEFAULT_ADAM)
        adam_kwargs["weight_decay"] = cfg.weight_decay
        adam_params = sdk.AdamParams(learning_rate=cfg.learning_rate, **adam_kwargs)

        # -- Stream-render dataset + (optional) ref cache ---------------------
        #
        # Render preference rows on the fly inside DataLoader workers so the
        # orchestrator never holds the full tokenized dataset in RAM. For
        # multi-epoch runs we additionally spool enriched pairs (datums +
        # ref logprobs) to a small append-only pickle log so the reference
        # trainer can be released after epoch 0 and epochs 1+ stream the
        # cache from disk. See fw-ai/cookbook#371 / #373 for OOM context.

        init_args = (
            cfg.tokenizer_model,
            resolved_renderer_name,
            max_seq_len,
            cfg.tokenizer_revision,
            cfg.tokenizer_trust_remote_code,
        )
        tokenizer_base_model = resolve_tokenizer_base_model(cfg.base_model, cfg.base_model_type)
        _init_pair_worker(*init_args, base_model=tokenizer_base_model)
        worker_init_fn = functools.partial(_init_pair_worker, *init_args, base_model=tokenizer_base_model)

        pair_dataset = _make_pair_dataset(cfg)
        if len(pair_dataset) == 0:
            raise DatasetError(f"No data found in {cfg.dataset}")
        pair_dataset, eval_pairs = _prepare_eval_pairs(cfg, pair_dataset)
        if eval_pairs:
            # Cache eval reference logprobs before training can release a
            # separate reference trainer or sampler.
            eval_pairs = asyncio.run(
                _ref_forward_batch(
                    eval_pairs,
                    reference,
                    asyncio.Semaphore(cfg.ref_cache_concurrency),
                    cfg.ref_cache_batch_size,
                )
            )

        num_workers = (
            cfg.render_workers
            if cfg.render_workers is not None
            else select_render_worker_count(available_parallel_tasks=len(pair_dataset))
        )
        cfg.render_workers = num_workers

        logger.info(
            "Streaming %d raw preference rows from %s (renderer=%s, workers=%d%s)",
            len(pair_dataset),
            cfg.dataset,
            resolved_renderer_name,
            num_workers,
            (f", max_pairs={cfg.max_pairs}" if cfg.max_pairs is not None else ""),
        )

        ref_cache_log: AppendOnlyPickleLog | None = None
        if cfg.epochs > 1:
            ref_cache_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="dpo_ref_"))
            ref_cache_log = stack.enter_context(AppendOnlyPickleLog(os.path.join(ref_cache_dir, "ref_cache.pkl")))

        def _on_ref_done() -> None:
            # Release the reference after the first epoch's training steps.
            # No-op when the reference shared the policy session (LoRA).
            nonlocal reference_job_id
            if not cfg.release_reference_after_cache:
                return
            if cfg.serverless:
                sampler.close()
            else:
                service.release_references()
            reference_job_id = None

        cursor = RawRowCursor(max_rows=len(pair_dataset) * cfg.epochs)
        cursor.resume(resume_info.data_consumed if resume_info else None)
        step = run_async_with_signals(
            _train_loop(
                pair_dataset,
                ref_cache_log,
                reference,
                policy,
                adam_params,
                cfg,
                step_offset,
                cursor=cursor,
                legacy_batches=resume_info.legacy_batches if resume_info else 0,
                ckpt=ckpt,
                worker_init_fn=worker_init_fn,
                on_ref_done=_on_ref_done,
                overlap_reference=cfg.serverless or reference_job_id not in (None, policy_job_id),
                training_shape_id=cfg.trainer.training_shape_id,
                eval_pairs=eval_pairs,
                # The same wrapper, so a callback disabled during setup stays off.
                notify=notify if progress_fn is not None else None,
            )
        )

        # -- Final checkpoint --------------------------------------------------

        trained_new_steps = step > step_offset
        # A run can stop after its last periodic checkpoint lands on the final
        # step, or after the final checkpoint but before promotion. Its resume
        # has no steps left, but must still export and promote the loaded weights.
        needs_model_finalization = resume_info is not None and bool(cfg.output_model_id)
        if cfg.save_final_checkpoint and (trained_new_steps or needs_model_finalization):
            cp_name = f"step-{step}"
            notify("checkpoint_saving", step=step)
            ref = ckpt.save(
                cp_name,
                resumable=trained_new_steps,
                promotable=final_checkpoint_promotable,
                data_consumed=cursor.value,
            )
            notify("checkpoint_saved", step=step, ref=ref)

            if getattr(cfg, "output_model_id", None):
                notify("promoting", model=cfg.output_model_id)
                # Name the checkpoint just saved: after a zero-step resume from an
                # older checkpoint, a newer export may still be on the trainer.
                ckpt.promote_latest(cfg.output_model_id, cfg.base_model, checkpoint_name=cp_name)
                notify("promoted", model=cfg.output_model_id)

        logger.info(
            "Training complete: %d optimizer steps (%d new); %s",
            step,
            step - step_offset,
            run_summary(
                started_at=run_started_at,
                service=service,
                training_tier=cfg.training_tier,
                serverless=cfg.serverless,
            ),
        )
        wandb_finish()
        return {"steps": step, "policy_job_id": policy_job_id, "reference_job_id": reference_job_id}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main(Config(log_path="./dpo_logs"))
