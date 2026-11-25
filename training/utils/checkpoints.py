"""Unified checkpoint API for cookbook training loops.

Collapses the old three-way split (DCP / sampler-full / sampler-LoRA) behind
two user-facing axes: ``resumable`` and ``promotable``. The control plane
(``FireworksClient.list_checkpoints(job_id)``) is the source of truth for
what checkpoints exist, their type, and promotability. The only
locally-persisted file is ``dataloader.json``, which maps checkpoint names
to the cookbook-owned recovery state that has no server-side representation:
the recipe step and dataset progress.

The helpers centralize checkpoint naming and resume metadata handling.

Recovery manifests pair a training checkpoint with the recipe step and row
cursor. Keep both together when resuming in a new process; restoring model
weights alone does not restore which dataset rows have already been consumed.


Usage::

    ckpt = TrainingCheckpoints(client, rlor_mgr,
                               trainer_id=job_id, log_path=cfg.log_path,
                               lora_rank=cfg.lora_rank)

    resume_info = ckpt.resume(
        init_from_checkpoint=cfg.init_from_checkpoint,
        warm_start_from_adapter=cfg.warm_start_from_adapter,
    )

    # periodic (RL / SFT)
    ckpt.save(f"step-{step}", resumable=True, promotable=False,
              data_consumed=data_consumed)

    # final
    ckpt.save(f"step-{step}", resumable=True, promotable=True,
              data_consumed=data_consumed)
    if cfg.output_model_id:
        ckpt.promote_latest(cfg.output_model_id, cfg.base_model)
"""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

import training.utils.fileio as fileio
from training.utils.checkpoint_manifest import (
    CheckpointClientState as CheckpointClientState,
    DATALOADER_SCHEMA_VERSION as DATALOADER_SCHEMA_VERSION,
    decode_dataloader_manifest,
    encode_dataloader_manifest,
    step_from_name,
)
from training.utils.dataloader import CursorState
from training.utils.errors import UserConfigError

DATALOADER_BASE_NAME = "dataloader.json"
DATALOADER_HISTORY_KEEP = 20

_RESUMABLE_TYPE_SUFFIXES = ("TRAINING", "TRAINING_LORA")

logger = logging.getLogger(__name__)

_URI_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_DNS_LABEL_RE = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")
_RUN_ID_RE = re.compile(r"^run-[0-9a-f]{32}$")


def _validate_logical_checkpoint_path(path: str) -> str:
    if not path:
        raise ValueError("checkpoint path must not be empty")
    if "\x00" in path or "\\" in path:
        raise ValueError("checkpoint path contains invalid characters")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise ValueError("checkpoint path contains empty or traversal segments")
        if not _DNS_LABEL_RE.fullmatch(segment):
            raise ValueError(f"checkpoint path segment {segment!r} is not a valid DNS label")
    return path


def _validate_serverless_cross_run_ref(checkpoint_ref: str) -> str:
    segments = checkpoint_ref.split("/")
    if len(segments) < 3:
        raise ValueError(
            "serverless cross-run checkpoints must use '<account>/run-<32 lowercase hex>/<checkpoint>'"
        )
    _validate_logical_checkpoint_path(checkpoint_ref)
    if not _RUN_ID_RE.fullmatch(segments[1]):
        raise ValueError(
            "serverless cross-run checkpoints must use '<account>/run-<32 lowercase hex>/<checkpoint>'"
        )
    return checkpoint_ref


# -- Public types --------------------------------------------------------------


@dataclass
class ResumeInfo:
    """Resolved resume state returned by :meth:`TrainingCheckpoints.resume`."""

    step: int = 0
    #: Cumulative raw rows from the source dataset (incl. drops / sample failures), across all runs.
    data_consumed: int = 0
    source_job_id: str | None = None
    cursor_state: CursorState | None = None
    #: Optimizer batches to skip from row zero for a checkpoint without a row
    #: cursor. Set only for an explicit same-trainer reference, which states
    #: that the checkpoint came from this run's dataset and batching.
    legacy_batches: int = 0


class CheckpointCommitError(RuntimeError):
    """The DCP was written but its recovery state was not committed.

    Raised by :meth:`TrainingCheckpoints.save` before any sampler export. The
    trained weights are intact, so a caller that must still deliver a model
    can export with ``save(name, resumable=False, promotable=True)``.
    Retrying ``save`` with the same name commits the original DCP and cursor
    without writing the DCP again. The original failure is ``__cause__``.
    """


@dataclass
class _SavedDcp:
    path: str
    logical_name: str | None = None
    pending_client_state: CheckpointClientState | None = None


class _CheckpointLister(Protocol):
    def list_checkpoints(self, job_id: str, *, page_size: int = 200) -> list[dict]: ...

    def promote_checkpoint(
        self, *, name: str, output_model_id: str, base_model: str
    ) -> dict: ...


# -- Helpers -------------------------------------------------------------------


def validate_warm_start_config(
    *,
    warm_start_from_adapter: str | None,
    init_from_checkpoint: str | None,
    lora_rank: int,
) -> None:
    """Validate cross-field constraints on warm-start inputs.

    Full-param warm-start is handled via ``cfg.base_model`` at session init,
    not via this API — this helper only checks the LoRA adapter path.
    """
    if warm_start_from_adapter and init_from_checkpoint:
        raise UserConfigError(
            "warm_start_from_adapter and init_from_checkpoint are mutually exclusive"
        )
    if warm_start_from_adapter and lora_rank == 0:
        raise UserConfigError(
            "warm_start_from_adapter requires lora_rank > 0. "
            "For full-param warm-start, set cfg.base_model to the promoted model "
            "resource name — the training session will initialize from it directly."
        )


TIMED_CHECKPOINTS_PER_RUN = 20


def timed_checkpoint_due(
    *,
    min_interval_s: float,
    since_last_save_s: float,
    elapsed_s: float,
    steps_done: int,
    total_steps: int,
) -> bool:
    """Whether a timed save point is due.

    Save points are spaced ``max(min_interval_s, estimated run time / 20)``
    apart, so long runs keep about 20 timed points. The run time is
    extrapolated from the observed time per step.
    """
    if min_interval_s <= 0 or steps_done <= 0:
        return False
    estimated_run_s = elapsed_s / steps_done * max(total_steps, steps_done)
    return since_last_save_s >= max(min_interval_s, estimated_run_s / TIMED_CHECKPOINTS_PER_RUN)


# Periodic checkpoints the SFT, DPO and ORPO recipes save when the cadence
# fields are left unset, so a run that stops early can resume. A full-parameter
# save writes the whole model and its optimizer state, so the step cadence is
# 50 rather than the 20 that managed jobs used.
DEFAULT_DCP_SAVE_INTERVAL = 50
DEFAULT_LORA_CHECKPOINT_INTERVAL_MINUTES = 30.0


@dataclass(frozen=True)
class CheckpointCadence:
    """Periodic checkpoint settings after defaults are applied."""

    dcp_save_interval: int
    """Steps between resumable checkpoints. 0 or less turns them off."""
    checkpoint_interval_minutes: float
    """Minimum minutes between timed save points. 0 turns the schedule off."""

    @property
    def schedule_on(self) -> bool:
        return self.checkpoint_interval_minutes > 0


def resolve_checkpoint_cadence(
    *,
    dcp_save_interval: int | None,
    checkpoint_interval_minutes: float | None,
    lora_rank: int,
) -> CheckpointCadence:
    """Fill in the periodic checkpoint fields a run left unset (``None``).

    LoRA runs default to the timed schedule
    (``checkpoint_interval_minutes=30``), whose save points are resumable and
    promotable. Full-parameter runs default to a resumable checkpoint every 50
    steps, because a promotable full-parameter save exports the whole model.
    An explicit value always wins: an explicit ``dcp_save_interval`` keeps a
    LoRA run on the step cadence, and the schedule replaces the step cadence
    when both are positive. Set both to 0 to turn periodic checkpoints off.
    """
    minutes = checkpoint_interval_minutes
    if minutes is None:
        use_schedule = lora_rank > 0 and dcp_save_interval is None
        minutes = DEFAULT_LORA_CHECKPOINT_INTERVAL_MINUTES if use_schedule else 0.0
    if minutes > 0:
        if dcp_save_interval is not None and dcp_save_interval > 0:
            logger.warning(
                "dcp_save_interval=%d is ignored because checkpoint_interval_minutes=%s is set",
                dcp_save_interval,
                minutes,
            )
        logger.info("Periodic checkpoints: each epoch end and at least every %s minutes", minutes)
        return CheckpointCadence(dcp_save_interval=0, checkpoint_interval_minutes=minutes)
    steps = DEFAULT_DCP_SAVE_INTERVAL if dcp_save_interval is None else dcp_save_interval
    if steps > 0:
        logger.info("Periodic checkpoints: every %d steps", steps)
    else:
        logger.info("Periodic checkpoints: off")
    return CheckpointCadence(dcp_save_interval=steps, checkpoint_interval_minutes=0.0)


def log_checkpoint_plan(
    cadence: CheckpointCadence,
    *,
    sampler_save_interval: int,
    save_final_checkpoint: bool,
    output_model_id: str | None,
) -> None:
    """Describe resolved save capabilities separately from model promotion."""
    if cadence.schedule_on:
        within_epoch = (
            f"every {sampler_save_interval} steps"
            if sampler_save_interval > 0
            else f"max({cadence.checkpoint_interval_minutes:g} minutes, estimated runtime / 20)"
        )
        logger.info("Checkpoint plan: resumable + promotable at epoch ends and %s", within_epoch)
    else:
        logger.info(
            "Checkpoint plan: DCP every %d steps; sampler export every %d steps (0 = off)",
            cadence.dcp_save_interval, sampler_save_interval,
        )
        if cadence.dcp_save_interval > 0 and sampler_save_interval == 0:
            logger.warning("Intermediate checkpoints are resumable only; set sampler_save_interval for inference evaluation.")
    logger.info(
        "Final checkpoint: %s; promotion: %s",
        "resumable + promotable" if save_final_checkpoint else "disabled",
        output_model_id or "disabled (no output_model_id)",
    )


def _short_name(resource_name: str) -> str:
    """Extract the trailing checkpoint id from a full resource name."""
    return resource_name.rstrip("/").rsplit("/", 1)[-1]


_SESSION_SUFFIX_RE = re.compile(r"-[0-9a-f]{8}$")
_RUN_SCOPED_NAME_RE = re.compile(r"^run-[0-9a-f]{32}[:-](.+)$")
_PROMOTABLE_FRESHNESS_TOLERANCE_S = 10.0
_PROMOTE_LIST_ATTEMPTS = 3
_CONFIRM_LIST_ATTEMPTS = 3


def _logical_name(short: str) -> str:
    """Strip the server-appended session suffix from a sampler checkpoint id.

    Sampler writes (``INFERENCE_*`` rows) get an 8-hex-char session id
    appended by the trainer (e.g. ``"step-5"`` -> ``"step-5-45dda197"``).
    DCP (``TRAINING*``) rows keep the original caller-supplied name. For
    skip-if-exists the caller's logical name is what should match.
    """
    return _SESSION_SUFFIX_RE.sub("", short)


def _public_logical_name(short: str) -> str:
    """Return the caller-visible logical name for a CP checkpoint id.

    Serverless training-session checkpoints are surfaced as
    ``<run_id>-<checkpoint_id>`` to keep multiple source runs unique. The
    cookbook caller only knows the trainer-side ``<checkpoint_id>`` it passed
    to ``save()``, so skip/wait checks compare against the suffix after the
    public run prefix. Accept the legacy ``<run_id>:<checkpoint_id>`` form too
    so in-flight jobs from older control planes still skip duplicate saves.
    """
    m = _RUN_SCOPED_NAME_RE.match(short)
    if m:
        short = m.group(1)
    return _logical_name(short)


def _logical_name_for_run(short: str, current_run_id: str | None = None) -> str:
    if current_run_id:
        for sep in ("-", ":"):
            prefix = f"{current_run_id}{sep}"
            if short.startswith(prefix):
                return _logical_name(short[len(prefix) :])
    return _public_logical_name(short)


def _is_run_scoped_name(short: str) -> bool:
    return _RUN_SCOPED_NAME_RE.match(short) is not None


def _belongs_to_run(short: str, current_run_id: str | None = None) -> bool:
    if current_run_id is None:
        # Without the owning run id, only legacy unscoped rows are safe to use.
        # A run-scoped row belongs to a specific source run under the shared
        # TrainingSession; treating it as eligible would let resume/promote/skip
        # pick another run's checkpoint.
        return not _is_run_scoped_name(short)
    return short.startswith(f"{current_run_id}-") or short.startswith(
        f"{current_run_id}:"
    )


def _is_resumable_row(row: dict) -> bool:
    ctype = row.get("checkpointType", "") or ""
    return any(ctype.endswith(suffix) for suffix in _RESUMABLE_TYPE_SUFFIXES)


def _parse_iso_time(value: str | None) -> datetime | None:
    """Parse an RFC3339 timestamp into an aware ``datetime``.

    Handles both microsecond-precision (``...123456Z``) and
    second-precision (``...Z``) forms used by the control plane.
    Returns ``None`` on missing / malformed input so callers can
    fall back without crashing.
    """
    if not value:
        return None
    s = value.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _newest_first(rows: list[dict]) -> list[dict]:
    """Sort rows newest-first by parsed ``createTime``.

    Lexicographic sort is wrong because the control plane mixes
    second-precision (``...:13Z``) and microsecond-precision
    (``...:13.123456Z``) timestamps in the same response: ``'Z' (90)
    > '.' (46)`` makes the older second-precision row sort newer than
    the newer microsecond-precision one, silently picking a stale
    checkpoint in :meth:`_latest_resumable` and :meth:`promote_latest`.
    Sort by parsed datetime instead (epoch fallback for unparseable
    values so they sort to the end).
    """
    NEG_INF = datetime.min.replace(tzinfo=timezone.utc)
    return sorted(
        rows,
        key=lambda r: _parse_iso_time(r.get("createTime")) or NEG_INF,
        reverse=True,
    )


@dataclass(frozen=True)
class _ExplicitCheckpointRef:
    checkpoint_name: str
    source_job_id: str | None
    restore_recipe_state: bool


def _parse_explicit_checkpoint_ref(
    spec: str,
    *,
    serverless: bool,
    trainer_id: str,
) -> _ExplicitCheckpointRef:
    """Resolve the recipe-facing checkpoint grammar.

    Dedicated trainers accept a logical checkpoint name or ``<job>:<name>``.
    Serverless trainers accept a current-run bare name or a
    fully-qualified ``<account>/<run>/<name>`` cross-run reference. Keeping
    this classification explicit is important because only reference forms
    whose contract denotes continuation can restore cookbook-owned step and
    dataloader state.
    """
    spec = spec.strip()
    if not spec:
        raise ValueError("init_from_checkpoint must not be empty")
    if "\\" in spec:
        raise ValueError(
            "init_from_checkpoint must use '/' path separators; "
            "backslash paths are not supported"
        )

    is_uri = _URI_RE.match(spec) is not None

    if serverless:
        if is_uri or spec.startswith("/"):
            raise ValueError(
                "serverless init_from_checkpoint does not support raw URI or "
                "absolute-path references; use a bare checkpoint name for the "
                "current run or '<account>/<run>/<checkpoint>' for another run"
            )
        if ":" in spec:
            session_id, checkpoint_name = spec.split(":", 1)
            if not session_id or not checkpoint_name:
                raise ValueError(
                    "serverless init_from_checkpoint must be a bare checkpoint "
                    "name or '<account>/<run>/<checkpoint>'"
                )
            if session_id != trainer_id:
                raise ValueError(
                    "serverless cross-run checkpoints require a fully-qualified "
                    "<account>/<run>/<checkpoint> reference"
                )
            if "/" in checkpoint_name:
                raise ValueError(
                    "a same-session checkpoint reference must use a bare "
                    "checkpoint name"
                )
            return _ExplicitCheckpointRef(
                _validate_logical_checkpoint_path(checkpoint_name),
                None,
                True,
            )
        if "/" in spec:
            return _ExplicitCheckpointRef(
                _validate_serverless_cross_run_ref(spec),
                None,
                False,
            )
        return _ExplicitCheckpointRef(
            _validate_logical_checkpoint_path(spec),
            None,
            True,
        )

    if is_uri or spec.startswith("/") or "/" in spec:
        raise ValueError(
            "dedicated init_from_checkpoint must be a logical checkpoint name "
            "or '<job_id>:<checkpoint_name>'"
        )
    if ":" not in spec:
        # Preserve the dedicated recipe contract: a bare name is trainer-state
        # initialization at recipe step 0. Shape-validation uses this for DPO
        # -> RL phase handoff on one trainer. Dedicated full resume is explicit
        # via "<current_job_id>:<checkpoint>" or control-plane auto-resume.
        return _ExplicitCheckpointRef(
            _validate_logical_checkpoint_path(spec),
            None,
            False,
        )

    source_job_id, checkpoint_name = spec.split(":", 1)
    if not source_job_id or not checkpoint_name:
        raise ValueError(
            "init_from_checkpoint must use '<job_id>:<checkpoint_name>'"
        )
    _validate_logical_checkpoint_path(source_job_id)
    _validate_logical_checkpoint_path(checkpoint_name)
    return _ExplicitCheckpointRef(
        checkpoint_name,
        None if source_job_id == trainer_id else source_job_id,
        source_job_id == trainer_id,
    )


# -- Main class ----------------------------------------------------------------


class TrainingCheckpoints:
    """Single cookbook-side checkpoint manager.

    Holds a reference to the live training client (for save / load RPCs on
    the trainer pod) and a control-plane client (for the authoritative list
    of checkpoints and for ``:promote``).
    """

    def __init__(
        self,
        client: Any,
        fw_client: _CheckpointLister,
        *,
        trainer_id: str,
        log_path: str,
        lora_rank: int = 0,
        serverless: bool = False,
        save_appear_timeout_s: float = 90.0,
        save_stabilize_s: float = 15.0,
        save_poll_s: float = 3.0,
        current_run_id: str | None = None,
        on_checkpoint_saved: Callable[[str, Path], None] | None = None,
    ) -> None:
        self._client = client
        self._fw_client = fw_client
        self._trainer_id = trainer_id
        self._log_path = log_path
        self._lora_rank = lora_rank
        # In serverless mode trainer_id is the TrainingSession id (not a job),
        # which changes how resume refs are built — see resume().
        self._serverless = serverless
        self._current_run_id = current_run_id if serverless else None
        self._save_appear_timeout_s = save_appear_timeout_s
        self._save_stabilize_s = save_stabilize_s
        self._save_poll_s = save_poll_s
        self._saved_dcps: dict[str, _SavedDcp] = {}
        self._superseded_dcp_names: set[str] = set()
        self._legacy_recovery: tuple[str, CheckpointClientState] | None = None
        self.last_optimizer_result = None
        self._last_local_dcp: str | None = None
        self._confirmed_promotable: dict | None = None
        self._on_checkpoint_saved = on_checkpoint_saved

    # -- Save --------------------------------------------------------------

    def save(
        self,
        name: str,
        *,
        resumable: bool,
        promotable: bool,
        data_consumed: int | None = None,
        sampler_metadata: Any | None = None,
        cursor_state: CursorState | None = None,
    ) -> str | None:
        """Save a checkpoint with the requested capabilities.

        Returns the exact DCP path returned by ``save_state`` when resumable,
        including a repeated save of the same name in this instance. A
        sampler-only save returns ``None``.

        ``resumable=True`` writes a DCP checkpoint (weights + optimizer),
        unless this instance already saved a DCP checkpoint named ``name``.
        ``promotable=True`` writes a sampler checkpoint. The sampler write is
        skipped if a row with the same name already exists on the control
        plane with ``promotable=True`` (e.g. produced earlier by
        RL weight sync in the same loop).

        ``data_consumed`` and the recipe step are persisted to
        ``dataloader.json`` under the resolved control-plane checkpoint name.
        That record commits the client half of the recovery point. Ignored
        when ``resumable=False``. Pass ``cursor_state`` instead of ``data_consumed``
        to also commit out-of-order progress. ``sampler_metadata`` rides on the sampler
        save (a decision calibration writes the checkpoint's ``decision.json``).

        If configured, ``on_checkpoint_saved`` publishes the exact DCP path
        and committed manifest before sampler export, including repeated saves.

        A dedicated DCP write first fences any manifest entries it might
        overwrite until the trainer returns the actual checkpoint path. If the
        DCP is written but its recovery state cannot be committed, :class:`CheckpointCommitError`
        is raised before sampler export; retry with the same name to commit
        the original DCP and state without rewriting the DCP.
        """
        if not (resumable or promotable):
            raise ValueError("save() requires at least one of resumable/promotable")

        if data_consumed is not None and cursor_state is not None:
            raise ValueError("pass either data_consumed or cursor_state")
        if cursor_state is not None:
            data_consumed = cursor_state.data_consumed
        client_state = (
            CheckpointClientState(step_from_name(name), data_consumed, cursor_state)
            if resumable and data_consumed is not None
            else None
        )

        dcp = None
        if resumable:
            if name in self._superseded_dcp_names:
                raise RuntimeError(f"Checkpoint {name!r} might have been superseded by a later dedicated save.")
            dcp = self._saved_dcps.get(name)
            if dcp is None:
                previous, retained = self._prepare_dataloader_manifest(client_state)
                uncertain = {
                    key: old for key, old in self._saved_dcps.items()
                    if self._may_overwrite_dcp(self._dcp_logical_name(_short_name(old.path)))
                }
                for key in uncertain:
                    del self._saved_dcps[key]
                self._superseded_dcp_names.update(uncertain)
                t0 = time.monotonic()
                logger.info("Saving DCP checkpoint '%s'...", name)
                self.last_optimizer_result = None
                saved = self._client.save_state(name)
                dcp = self._saved_dcps[name] = _SavedDcp(saved.path, pending_client_state=client_state)
                logical = self._dcp_logical_name(_short_name(dcp.path))
                if not self._serverless:
                    self._last_local_dcp = logical
                    for key, old in uncertain.items():
                        if self._dcp_logical_name(_short_name(old.path)) != logical:
                            self._saved_dcps[key] = old
                            self._superseded_dcp_names.remove(key)
                if previous != retained or logical in previous:
                    # The acknowledged path identifies the only possible overwrite.
                    try:
                        self._write_all_dataloader({k: v for k, v in previous.items() if k != logical})
                    except Exception as error:
                        raise CheckpointCommitError(
                            f"Checkpoint {name!r} was saved, but its recovery state was not committed."
                        ) from error
                logger.info("DCP checkpoint '%s' saved (%.1fs)", name, time.monotonic() - t0)
            else:
                # A periodic and final save at the same step share one DCP.
                logger.info("DCP checkpoint '%s' already saved by this run — skipping redundant save.", name)

            if client_state is not None:
                # Retry a partial commit with the immutable state originally
                # bound to this DCP. A later same-step save may commit drops.
                if dcp.pending_client_state is None:
                    dcp.pending_client_state = client_state
                try:
                    self._commit_client_state(name, dcp)
                except Exception as error:
                    raise CheckpointCommitError(
                        f"Checkpoint {name!r} was saved, but its recovery state was not "
                        f"committed: {error}. Retry save() with the same name to commit it."
                    ) from error
                if self._on_checkpoint_saved is not None:
                    self._on_checkpoint_saved(dcp.path, Path(self._log_path) / DATALOADER_BASE_NAME)
                dcp.pending_client_state = None

        if promotable:
            # A hotload delta may already use name. Preserve its published
            # bytes when exporting the full-parameter promotable BASE.
            sampler_name = f"{name}-base" if self._lora_rank == 0 else name
            self._confirmed_promotable = self._existing_promotable(name)
            if self._confirmed_promotable is not None:
                if sampler_metadata is not None:
                    raise RuntimeError(
                        f"Sampler checkpoint '{name}' already exists; a save that carries "
                        "sampler_metadata is never skipped, so use a new checkpoint name."
                    )
                logger.info(
                    "Sampler checkpoint '%s' already promotable on control plane — "
                    "skipping redundant save.",
                    name,
                )
            else:
                t1 = time.time()
                sampler_save_started = datetime.now(timezone.utc)
                logger.info("Saving sampler checkpoint '%s'...", sampler_name)
                if sampler_metadata is None:
                    self._client.save_weights_for_sampler(sampler_name, checkpoint_type="base")
                else:
                    self._client.save_weights_for_sampler(sampler_name, checkpoint_type="base", metadata=sampler_metadata)
                logger.info(
                    "Sampler checkpoint '%s' saved (%.1fs)", sampler_name, time.time() - t1
                )
                actual_name = self._wait_for_promotable_after_save(
                    name=sampler_name,
                    save_started=sampler_save_started,
                    appear_timeout_s=self._save_appear_timeout_s,
                    poll_s=self._save_poll_s,
                )
                if actual_name and actual_name != name:
                    logger.info(
                        "Sampler server-stored name %r differs from caller name %r; "
                        "using control-plane row for subsequent promotion.",
                        actual_name,
                        name,
                    )

        return dcp.path if dcp is not None else None

    # -- Resume ------------------------------------------------------------

    def resume(
        self,
        *,
        init_from_checkpoint: str | None = None,
        warm_start_from_adapter: str | None = None,
        restore_optimizer: bool = True,
        prefer_current_run: bool = False,
        strict_resume: bool = False,
        validate_cursor: Callable[[CursorState], None] | None = None,
    ) -> ResumeInfo | None:
        """Determine resume state and load weights into the live client.

        Priority:

        1. ``init_from_checkpoint`` — explicit DCP load. A dedicated
           current-job-qualified ref or serverless current-run ref resumes the
           recipe step/cursor; dedicated bare/path/cross-job and serverless
           cross-run refs restore trainer state. Serverless cross-run refs also
           restore the recipe cursor when committed client state is present.
           Set ``restore_optimizer=False`` for a weights-only warm start; this
           always resets the recipe position as well.
        2. Newest resumable row on the control plane — auto-resume.
        3. ``warm_start_from_adapter`` — HF PEFT adapter (weights only).
        4. Fresh start (returns ``None``).

        ``prefer_current_run=True`` opts managed continuation into using newer
        current-run recovery points instead of its previous-attempt reference.
        It has no effect on weights-only initialization.

        Auto-resume fails if checkpoint listing fails: that says nothing about
        whether recovery state exists. When ``dataloader.json`` holds committed
        recovery state but the current trainer has no resumable checkpoint (the
        usual case for a re-run with the same ``log_path`` and a new trainer),
        ``strict_resume=True`` fails rather than discard that progress; by
        default the run starts fresh with a warning.

        `validate_cursor` receives the selected checkpoint's loader snapshot
        before any trainer state is loaded; raise to reject the checkpoint.
        """
        def check_cursor(state: CheckpointClientState | None) -> None:
            if validate_cursor is not None and state is not None and state.cursor_state is not None:
                validate_cursor(state.cursor_state)

        self._legacy_recovery = None
        self.last_optimizer_result = None
        self._last_local_dcp = None
        self._saved_dcps.clear()
        self._superseded_dcp_names.clear()
        validate_warm_start_config(
            warm_start_from_adapter=warm_start_from_adapter,
            init_from_checkpoint=init_from_checkpoint,
            lora_rank=self._lora_rank,
        )

        explicit_ref = (
            _parse_explicit_checkpoint_ref(
                init_from_checkpoint,
                serverless=self._serverless,
                trainer_id=self._trainer_id,
            )
            if init_from_checkpoint else None
        )
        if (
            self._serverless
            and prefer_current_run
            and restore_optimizer
            and init_from_checkpoint
            and "/" in init_from_checkpoint
        ):
            # A replacement run should continue from its own checkpoints once
            # any exist. The explicit cross-run ref is only the previous attempt.
            client_states, manifest_is_versioned = self._read_all_dataloader()
            # A newer run can overwrite the same logical manifest key, so its
            # cursor cannot prove that the older explicit ref is safe to load.
            latest = self._latest_resumable(
                committed_names=set(client_states) if manifest_is_versioned else None,
                raise_if_uncommitted=False,
            )
            if latest:
                explicit_ref = None

        if explicit_ref:
            ref = explicit_ref
            if ref.restore_recipe_state and restore_optimizer:
                state, manifest_is_versioned = self._read_dataloader(
                    ref.checkpoint_name
                )
                if state is None and manifest_is_versioned:
                    raise UserConfigError(
                        "Checkpoint "
                        f"{ref.checkpoint_name!r} has no committed client recovery "
                        "state. Choose a checkpoint present in dataloader.json or "
                        "use a weights-only initialization."
                    )
                check_cursor(state)
                path = self._client.resolve_checkpoint_path(ref.checkpoint_name)
                logger.info(
                    "Resuming from explicit same-trainer checkpoint: %s",
                    ref.checkpoint_name,
                )
                t0 = time.time()
                self._client.load_state_with_optimizer(path)
                logger.info("Checkpoint loaded: %s (%.1fs)", path, time.time() - t0)
                return self._resume_local_checkpoint(ref.checkpoint_name, state, explicit=True)
            logical_name = ref.checkpoint_name.rsplit("/", 1)[-1]
            carried_state = None
            if self._serverless and "/" in ref.checkpoint_name and restore_optimizer:
                carried_state, manifest_is_versioned = self._read_dataloader(logical_name)
                if carried_state is None and manifest_is_versioned:
                    raise UserConfigError(
                        f"Checkpoint {ref.checkpoint_name!r} has no committed client "
                        "recovery state. Choose a checkpoint present in dataloader.json "
                        "or use a weights-only initialization."
                    )
            check_cursor(carried_state)
            path = self._client.resolve_checkpoint_path(
                ref.checkpoint_name,
                source_job_id=ref.source_job_id,
            )
            if carried_state is not None:
                logger.info(
                    "Resuming trainer and recipe state from cross-run checkpoint: %s",
                    ref.checkpoint_name,
                )
            else:
                logger.info(
                    "Initializing trainer state from %s (weights restored; optimizer %s; "
                    "recipe step and dataset cursor reset to 0)",
                    path,
                    "restored" if restore_optimizer else "reset",
                )
            t0 = time.time()
            if restore_optimizer:
                self._client.load_state_with_optimizer(path)
            else:
                self._client.load_state(path)
            logger.info("Checkpoint loaded (%.1fs)", time.time() - t0)
            if carried_state is not None:
                return ResumeInfo(
                    step=carried_state.step,
                    data_consumed=carried_state.data_consumed,
                    cursor_state=carried_state.cursor_state,
                    source_job_id=None,
                )
            return ResumeInfo(
                step=0,
                data_consumed=0,
                source_job_id=ref.source_job_id,
            )

        client_states, manifest_is_versioned = self._read_all_dataloader()
        latest = self._latest_resumable(
            committed_names=set(client_states) if manifest_is_versioned else None
        )
        if latest:
            short = _short_name(latest["name"])
            logical = self._dcp_logical_name(short)
            state = client_states.get(logical)
            check_cursor(state)
            # In serverless mode the pooled multi-session trainer namespaces
            # checkpoints under the current run/session itself and rejects a
            # cross_job://<session_id>/<name> ref (session_id is not a source
            # job, and CP rows are public run-scoped ids). Resume from the
            # trainer-side logical name so the trainer prepends its current run
            # prefix; the dedicated path also uses the local trainer namespace
            # because cross_job://<same-trainer>/<name> points at the global
            # durable checkpoint prefix and can miss still-local trainer state.
            path = self._client.resolve_checkpoint_path(logical, source_job_id=None)
            logger.info("Resuming from control-plane row: %s", short)
            t0 = time.time()
            self._client.load_state_with_optimizer(path)
            logger.info("Checkpoint loaded: %s (%.1fs)", path, time.time() - t0)
            return self._resume_local_checkpoint(logical, state, explicit=False)

        if client_states:
            if strict_resume:
                raise UserConfigError(
                    "Client recovery state exists in dataloader.json, but the current "
                    "trainer has no resumable checkpoint. Reattach the original trainer "
                    "or choose an explicit initialization checkpoint; use a new log_path "
                    "for an intentional fresh run."
                )
            logger.warning(
                "dataloader.json under %s holds recovery state from an earlier run, but this "
                "trainer has no resumable checkpoint; starting fresh. Use a new log_path to "
                "keep runs apart, or strict_resume=True to fail instead.",
                self._log_path,
            )

        if warm_start_from_adapter:
            logger.info("Fresh start with HF adapter: %s", warm_start_from_adapter)
            t0 = time.time()
            self._client.load_adapter(warm_start_from_adapter)
            logger.info("Adapter loaded (%.1fs)", time.time() - t0)
            return ResumeInfo(step=0, data_consumed=0, source_job_id=None)

        logger.info("Starting at step 0 from base model (no checkpoint)")
        return None

    # -- Promote -----------------------------------------------------------

    def promote_latest(
        self,
        output_model_id: str,
        base_model: str,
        *,
        checkpoint_name: str | None = None,
    ) -> dict:
        """Promote the newest promotable row on the control plane.

        When checkpoint_name is supplied, only that logical checkpoint or its
        full-parameter BASE export (``{name}-base``) in the current run is
        eligible. Missing final exports must not fall back to an earlier
        snapshot (for example a frozen DPO reference).

        No local lookup. Works identically for full and LoRA runs; in LoRA
        runs this transparently picks up the most recent
        weight-sync sampler row without requiring an explicit final
        sampler save.

        The sampler row confirmed by this instance's most recent promotable
        ``save()`` (written or skipped as already present) stays eligible even
        if a later list omits it; an unconfirmed save clears it. An empty list
        is retried before raising.
        """
        rows: list[dict] = []
        list_error: Exception | None = None
        for attempt in range(_PROMOTE_LIST_ATTEMPTS):
            if attempt:
                time.sleep(self._save_poll_s)
            try:
                listed = self._list_checkpoints()
                list_error = None
            except Exception as e:
                logger.warning("list_checkpoints before promote failed: %s", e)
                listed, list_error = [], e
            rows = self._promotable_candidates(listed, checkpoint_name)
            if rows:
                break
        if not rows:
            if list_error is not None:
                raise list_error
            raise RuntimeError(
                f"No promotable checkpoints found for trainer job '{self._trainer_id}'"
                + (f" matching {checkpoint_name!r}" if checkpoint_name is not None else "")
                + ". "
                "Call save(promotable=True) or run a promotable weight sync first."
            )
        # Use the 4-segment resource name end-to-end: the SDK accepts
        # ``name=`` directly, so we hand the row's ``name`` field through
        # without disassembly. See the public docs page on saving and
        # loading (``/fine-tuning/training-api/saving-and-loading``) for
        # the full promote API contract.
        full_name = rows[0]["name"]
        logger.info(
            "Promoting newest promotable checkpoint: %s -> %s",
            _short_name(full_name),
            output_model_id,
        )
        return self._fw_client.promote_checkpoint(
            name=full_name,
            output_model_id=output_model_id,
            base_model=base_model,
        )

    # -- Internal ----------------------------------------------------------

    def _list_checkpoints(self) -> list[dict]:
        return self._fw_client.list_checkpoints(self._trainer_id)

    def _promotable_candidates(
        self, listed: list[dict], checkpoint_name: str | None
    ) -> list[dict]:
        rows = [
            r for r in listed if r.get("promotable") and self._row_matches_current_run(r)
        ]
        confirmed = self._confirmed_promotable
        if confirmed is not None and all(r.get("name") != confirmed["name"] for r in rows):
            rows.append(confirmed)
        if checkpoint_name is not None:
            names = {checkpoint_name}
            if self._lora_rank == 0:
                names.add(f"{checkpoint_name}-base")
            rows = [r for r in rows if self._trainer_logical_name(_short_name(r["name"])) in names]
        return _newest_first(rows)

    def _commit_client_state(self, name: str, dcp: _SavedDcp) -> None:
        """Commit the immutable state bound to ``dcp``."""
        pending = dcp.pending_client_state
        assert pending is not None
        if dcp.logical_name is None:
            if pending.cursor_state is not None:
                # Async cursors key on the exact saved DCP; never a guess.
                dcp.logical_name = self._confirm_saved_dcp(dcp.path)
            else:
                dcp.logical_name = self._dcp_logical_name(_short_name(dcp.path))
            if dcp.logical_name != name:
                logger.info(
                    "DCP server-stored name %r differs from caller name %r; "
                    "dataloader.json keyed on server name for resume alignment.",
                    dcp.logical_name,
                    name,
                )
        self._write_dataloader(dcp.logical_name, pending)

    def _confirm_saved_dcp(self, path: str) -> str:
        """Verify the acknowledged DCP name without comparing client and server clocks."""
        expected = self._dcp_logical_name(_short_name(path))

        def listed() -> bool:
            return any(
                _is_resumable_row(row)
                and self._row_matches_current_run(row)
                and self._dcp_logical_name(_short_name(row.get("name", ""))) == expected
                for row in self._list_checkpoints()
            )

        error = None
        deadline = time.monotonic() + self._save_appear_timeout_s
        while True:
            try:
                if listed():
                    break
            except AttributeError as exc:
                raise RuntimeError("Cannot confirm the saved DCP name for async recovery") from exc
            except Exception as exc:
                error = exc
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"Timed out waiting to confirm the saved DCP {expected!r} for async recovery"
                ) from error
            time.sleep(min(remaining, self._save_poll_s))

        # The control plane can briefly lose the row as it consolidates listings.
        time.sleep(self._save_stabilize_s)
        error = None
        for attempt in range(_CONFIRM_LIST_ATTEMPTS):
            try:
                if listed():
                    return expected
            except Exception as exc:
                error = exc
            if attempt + 1 < _CONFIRM_LIST_ATTEMPTS:
                time.sleep(self._save_poll_s)
        raise RuntimeError(f"The saved DCP {expected!r} is no longer visible for async recovery") from error

    def _wait_for_promotable_after_save(
        self,
        *,
        name: str,
        save_started: datetime,
        appear_timeout_s: float,
        poll_s: float,
    ) -> str | None:
        """Wait until a freshly-saved sampler row is visible on the CP.

        Fast-checkpoint sampler saves are discovered through a regional scan,
        which can lag the trainer RPC return briefly. Without this wait the
        next ``promote_latest`` call can observe an empty checkpoint list even
        though the sampler bytes were written successfully.
        """
        deadline = time.time() + appear_timeout_s
        while time.time() < deadline:
            try:
                row = self._promotable_row(name, min_create_time=save_started)
            except AttributeError as e:
                logger.warning(
                    "list_checkpoints not implemented on control-plane client (%s); "
                    "cannot confirm sampler checkpoint %r surfaced.",
                    e,
                    name,
                )
                return None
            except Exception as e:
                logger.debug(
                    "list_checkpoints during sampler save-resolution failed: %s; retrying.",
                    e,
                )
                time.sleep(poll_s)
                continue
            if row:
                self._confirmed_promotable = row
                return _short_name(row["name"])
            time.sleep(poll_s)

        logger.warning(
            "Timed out after %.0fs waiting for sampler checkpoint %r to surface "
            "as promotable; continuing and letting promote_latest perform the "
            "final control-plane check.",
            appear_timeout_s,
            name,
        )
        return None

    def _latest_resumable(
        self,
        *,
        committed_names: set[str] | None = None,
        raise_if_uncommitted: bool = True,
    ) -> dict | None:
        # A failed lookup says nothing about whether recovery state exists.
        # Preserve the error instead of silently restarting the recipe at zero.
        rows = [
            r
            for r in self._list_checkpoints()
            if _is_resumable_row(r) and self._row_matches_current_run(r)
        ]
        rows = _newest_first(rows)
        if committed_names is not None:
            committed_rows = [
                row
                for row in rows
                if self._dcp_logical_name(_short_name(row.get("name", "")))
                in committed_names
            ]
            if rows and not committed_rows and raise_if_uncommitted:
                raise UserConfigError(
                    "Resumable DCP checkpoints exist, but none has committed "
                    "client recovery state in dataloader.json. The latest save "
                    "may have been interrupted; explicitly choose a known-good "
                    "checkpoint or start a weights-only initialization."
                )
            if len(committed_rows) != len(rows):
                logger.warning(
                    "Ignoring %d DCP checkpoint(s) without committed client "
                    "recovery state; resuming the newest complete pair.",
                    len(rows) - len(committed_rows),
                )
            rows = committed_rows
        return rows[0] if rows else None

    def _row_matches_current_run(self, row: dict) -> bool:
        if not self._serverless:
            return True
        return _belongs_to_run(_short_name(row.get("name", "")), self._current_run_id)

    def _dcp_logical_name(self, short: str) -> str:
        if self._current_run_id:
            for sep in ("-", ":"):
                short = short.removeprefix(f"{self._current_run_id}{sep}")
        return short

    def _trainer_logical_name(self, short: str) -> str:
        if self._serverless:
            return _logical_name_for_run(short, self._current_run_id)
        return _logical_name(short)

    def has_promotable(self, name: str) -> bool:
        """Whether ``name`` is already a promotable checkpoint of this run on the control plane."""
        return self._existing_promotable(name) is not None

    def _existing_promotable(self, name: str) -> dict | None:
        row = self._existing_promotable_row(name)
        if row is None and self._lora_rank == 0:
            row = self._existing_promotable_row(f"{name}-base")
        return row

    def _existing_promotable_row(self, name: str) -> dict | None:
        """Return ``name``'s promotable control-plane row, if any.

        Failures are non-fatal: on error we proceed with the save. Save names
        must stay distinct from snapshots currently referenced by hotload.
        """
        try:
            row = self._promotable_row(name)
        except Exception as e:
            logger.warning(
                "Control-plane list_checkpoints failed during skip-check (%s); "
                "proceeding with sampler write.",
                e,
            )
            return None
        return row

    def _promotable_row(
        self,
        name: str,
        *,
        min_create_time: datetime | None = None,
    ) -> dict | None:
        rows = _newest_first(
            [r for r in self._list_checkpoints() if r.get("promotable")]
        )
        freshness_floor = None
        if min_create_time is not None:
            freshness_floor = min_create_time - timedelta(
                seconds=_PROMOTABLE_FRESHNESS_TOLERANCE_S
            )
        for row in rows:
            if not self._row_matches_current_run(row):
                continue
            if self._trainer_logical_name(_short_name(row.get("name", ""))) != name:
                continue
            if freshness_floor is not None:
                create_time = _parse_iso_time(row.get("createTime"))
                if create_time is not None and create_time < freshness_floor:
                    continue
            return row
        return None

    def _resume_local_checkpoint(
        self, name: str, state: CheckpointClientState | None, *, explicit: bool
    ) -> ResumeInfo:
        if state is None:
            state = CheckpointClientState(step_from_name(name), 0)
            self._legacy_recovery = (name, state)
        if not self._serverless:
            self._last_local_dcp = self._dcp_logical_name(_short_name(name))
        legacy_batches = 0
        if state.step and not state.data_consumed and state.cursor_state is None:
            # The optimizer step locates the next batch only if the checkpoint
            # came from this dataset and batching. A trainer reattached with a
            # fresh log_path cannot show that, so only an explicit reference
            # to this trainer's checkpoint opts in.
            if explicit:
                legacy_batches = state.step
                logger.warning(
                    "Checkpoint %r has no row cursor. Recovering the data position from "
                    "optimizer step %d; this requires the original dataset order and batching.",
                    name,
                    state.step,
                )
            else:
                ref = name if self._serverless else f"{self._trainer_id}:{name}"
                logger.warning(
                    "Checkpoint %r has no row cursor in %s. Training continues from optimizer "
                    "step %d with data from row 0. If this checkpoint came from an earlier run "
                    "of this trainer with the same dataset and batching, rerun with "
                    "init_from_checkpoint=%r to skip the batches it already trained.",
                    name,
                    self._dataloader_path(),
                    state.step,
                    ref,
                )
        return ResumeInfo(
            step=state.step,
            data_consumed=state.data_consumed,
            cursor_state=state.cursor_state,
            source_job_id=None if self._serverless else self._trainer_id,
            legacy_batches=legacy_batches,
        )

    def _dataloader_path(self) -> str:
        return fileio.join(self._log_path, DATALOADER_BASE_NAME)

    def _read_all_dataloader(self) -> tuple[dict[str, CheckpointClientState], bool]:
        path = self._dataloader_path()
        return decode_dataloader_manifest(fileio.read_text(path), path)

    def _write_all_dataloader(
        self, states: dict[str, CheckpointClientState]
    ) -> None:
        fileio.makedirs(self._log_path)
        fileio.write_json(self._dataloader_path(), encode_dataloader_manifest(states))

    def _may_overwrite_dcp(self, name: str) -> bool:
        if self._serverless:
            return False
        anchor = self._last_local_dcp
        # A completed update advances the physical step. The reported ID can be
        # session-local, so use it as evidence of an update, never as a DCP path.
        metrics = getattr(self.last_optimizer_result, "metrics", None) or {}
        step = metrics.get("step_id:last", metrics.get("step_id"))
        advanced = type(step) in (int, float) and math.isfinite(step) and step > 0
        return not (
            anchor is not None
            and re.fullmatch(r"step-\d+", anchor)
            and re.fullmatch(r"step-\d+", name)
            and (step_from_name(name) < step_from_name(anchor) or (name == anchor and advanced))
        )

    def _prepare_dataloader_manifest(
        self, client_state: CheckpointClientState | None
    ) -> tuple[dict[str, CheckpointClientState], dict[str, CheckpointClientState]]:
        states, versioned = self._read_all_dataloader()
        if client_state is None and not versioned and not states and self._legacy_recovery is None:
            return states, states
        if not versioned and self._legacy_recovery is not None:
            name, state = self._legacy_recovery
            states.setdefault(name, state)
        # Dedicated saves use the physical trainer step. Fence any entry the
        # write could replace until the backend acknowledges its exact path.
        retained = {name: state for name, state in states.items() if not self._may_overwrite_dcp(name)}
        if not versioned or retained != states:
            self._write_all_dataloader(retained)
        return states, retained

    def _write_dataloader(self, name: str, state: CheckpointClientState) -> None:
        states, _ = self._read_all_dataloader()
        # Dict order is the recovery-point commit order. Refresh an existing
        # name as well: a same-trainer run can reuse checkpoint names after its
        # recipe step resets.
        states.pop(name, None)
        states[name] = state
        if len(states) > DATALOADER_HISTORY_KEEP:
            states = dict(list(states.items())[-DATALOADER_HISTORY_KEEP:])
        self._write_all_dataloader(states)

    def _read_dataloader(
        self, name: str
    ) -> tuple[CheckpointClientState | None, bool]:
        states, manifest_is_versioned = self._read_all_dataloader()
        return states.get(name), manifest_is_versioned
