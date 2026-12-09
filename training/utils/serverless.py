"""Serverless managed training setup helpers.

The serverless counterpart to ``build_service_client`` in
``training/utils/service.py``: connects to a shared, already-running pooled
trainer through the gateway serverless surface
(``{FIREWORKS_BASE_URL}/training/v1/serverless``) instead of provisioning a
dedicated trainer, and routes checkpoint list/promote through the session-scoped
endpoints. Returns the same handles ``sft_loop.main`` consumes for the dedicated
path so the training loop is identical from there on.
"""

from __future__ import annotations

import logging
import shlex
import sys
import time
from importlib import metadata
from http import HTTPStatus
from collections.abc import Callable
from typing import Any

from fireworks.training.sdk import (
    APIStatusError,
    FiretitanServiceClient,
    FiretitanTrainingClient,
    FireworksClient,
    RequestFailedError,
)

from training.utils.checkpoints import TrainingCheckpoints
from training.utils.client import DEFAULT_TIMEOUT_S, ReconnectableClient
from training.utils.errors import SdkVersionError
from training.utils.sft_runtime import SFTRuntime

logger = logging.getLogger(__name__)

_SERVERLESS_PATH = "/training/v1/serverless"

MIN_TRAINING_SDK_VERSION = "1.2.44"
"""Keep equal to the ``fireworks-ai`` floor in pyproject.toml (a unit test checks).

An editable install records its dependencies once, so pulling a newer cookbook
into an existing environment leaves an older SDK in place; checking at runtime
turns the resulting TypeError into an upgrade command."""


def require_training_sdk(minimum: str = MIN_TRAINING_SDK_VERSION) -> None:
    """Raise :class:`SdkVersionError` when the installed ``fireworks-ai`` is older than ``minimum``.

    Skips the check when ``packaging`` or the package metadata is missing, or
    the version is unparseable (for example, the SDK imported from a source tree).
    """
    try:
        from packaging.version import Version  # transitive via transformers; not a direct dependency

        installed = metadata.version("fireworks-ai")
        too_old = Version(installed) < Version(minimum)
    except (ImportError, metadata.PackageNotFoundError, ValueError):  # InvalidVersion is a ValueError
        return
    if too_old:
        # Name the interpreter running training: a bare ``pip`` may belong to another environment.
        spec = f"fireworks-ai>={minimum},<2"
        head = f"fireworks-ai {installed} is installed; this cookbook needs {minimum} or later. "
        # Each command sits on its own line with nothing after it, so a copy picks up no punctuation.
        if sys.platform == "win32":
            # sys.platform names the interpreter, not the shell, so label each shell's form.
            # PowerShell needs the call operator before a quoted program and escapes ' by doubling.
            ps_python = "'" + sys.executable.replace("'", "''") + "'"
            raise SdkVersionError(
                head + "Upgrade it for the Python that runs training, then rerun.\n"
                f"  PowerShell: & {ps_python} -m pip install -U '{spec}'\n"
                f'  Command Prompt or Git Bash: "{sys.executable}" -m pip install -U "{spec}"\n'
                f'  With uv: uv pip install --python "{sys.executable}" -U "{spec}"'
            )
        python = shlex.quote(sys.executable)
        requirement = shlex.quote(spec)
        raise SdkVersionError(
            head + "Upgrade it for the Python that runs training, then rerun:\n"
            f"  {python} -m pip install -U {requirement}\n"
            f"  With uv: uv pip install --python {python} -U {requirement}"
        )


def validate_training_tier(*, serverless: bool, training_tier: str | None) -> None:
    """Static check: only Serverless runs have a training tier."""
    if training_tier is not None and not serverless:
        raise ValueError(f"training_tier={training_tier!r} requires serverless=True")


def training_tier_kwargs(training_tier: str | None) -> dict[str, str]:
    """``create_*_training_client`` kwargs; unset leaves the SDK default."""
    return {"training_tier": training_tier} if training_tier is not None else {}


def run_summary(*, started_at: float, service: Any, training_tier: str | None, serverless: bool = True) -> str:
    """End-of-run wall time and tier, e.g. ``wall time 0:12:05, tier free``.

    ``started_at`` is a ``time.monotonic()`` reading from the start of the run.
    The tier is the config value, else the service's resolved default, else the
    server default (paid). Non-serverless runs report ``dedicated``.
    """
    seconds = max(0, int(time.monotonic() - started_at))
    wall = f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
    if not serverless:
        return f"wall time {wall}, tier dedicated"
    tier = training_tier or getattr(service, "default_training_tier", None)
    return f"wall time {wall}, tier {getattr(tier, 'value', tier) or 'paid'}"


def gateway_root_url(base_url: str) -> str:
    """The gateway root of ``base_url``, which may already name a training surface."""
    root = base_url.rstrip("/")
    for suffix in (_SERVERLESS_PATH, "/training/v1"):
        if root.endswith(suffix):
            return root[: -len(suffix)]
    return root


def serverless_base_url(base_url: str) -> str:
    """The serverless training surface for a gateway root or surface URL."""
    return gateway_root_url(base_url) + _SERVERLESS_PATH


class ServerlessCheckpointClient:
    """Adapts the SDK's session-scoped checkpoint endpoints to the control-plane
    client protocol that ``TrainingCheckpoints`` expects (``_CheckpointLister``).

    In serverless mode checkpoint list/promote target the owning
    ``TrainingSession`` (``accounts/{a}/trainingSessions/{s}/checkpoints``)
    rather than the ``rlorTrainerJobs`` path. Save/load still go through the
    live training client to the pooled trainer; only list + promote diverge.
    """

    def __init__(self, fw_client: FireworksClient, account_id: str) -> None:
        self._fw = fw_client
        self.account_id = account_id

    def _session_name(self, session_id: str) -> str:
        return f"accounts/{self.account_id}/trainingSessions/{session_id}"

    def list_checkpoints(self, job_id: str, *, page_size: int = 200) -> list[dict]:
        # ``job_id`` is the TrainingCheckpoints trainer_id, which is the
        # owning TrainingSession id in serverless mode.
        return self._fw.list_training_session_checkpoints(
            self._session_name(job_id), page_size=page_size
        )

    def promote_checkpoint(
        self, *, name: str, output_model_id: str, base_model: str
    ) -> dict:
        return self._fw.promote_session_checkpoint(
            name=name, output_model_id=output_model_id, base_model=base_model
        )


def enable_serverless_supervised_409_retry(service: FiretitanServiceClient) -> None:
    """Opt an existing SFT/DPO serverless service into capacity-409 retries.

    Older supported SDK releases lack this optional hook; leave their retry
    behavior unchanged rather than preventing training from starting. Call
    before creating or resuming a training client. This does not select a
    trainer backend or opt other workloads in.
    """
    enable_retry = getattr(service, "_enable_serverless_supervised_409_retry", None)
    if enable_retry is not None:
        enable_retry()


def close_serverless_session(service: FiretitanServiceClient) -> None:
    """Close ``service``'s serverless training session, releasing its quota
    slot immediately instead of waiting out the idle grace. No-op on older
    supported SDK releases without the hook; their sessions expire naturally."""
    close_session = getattr(service, "delete_training_session", None)
    if close_session is not None:
        close_session()


def describe_serverless_start_error(exc: BaseException) -> tuple[str, str] | None:
    """Return ``(kind, plain message)`` for a known session-start failure, else ``None``.

    Kinds: ``unsupported_model`` (HTTP 412), ``run_limit`` (HTTP 429), and
    ``setup_failed`` (the session started but model setup failed; the SDK
    error does not say whether the model or the LoRA rank caused it).
    """
    if isinstance(exc, APIStatusError):
        if exc.status_code == HTTPStatus.PRECONDITION_FAILED:
            return (
                "unsupported_model",
                "Serverless training could not start. Check that the model supports serverless training or retry later.",
            )
        if exc.status_code == HTTPStatus.TOO_MANY_REQUESTS:
            return (
                "run_limit",
                "Serverless training is at a run limit, usually your account's limit of concurrent runs. "
                "Another run of yours, including one stopped without cleanup in the last 15 minutes, "
                "may hold the slot. Wait for it to end or retry later.",
            )
        return None
    if isinstance(exc, RequestFailedError):
        return (
            "setup_failed",
            "Serverless model setup failed. Check that the model and LoRA rank are supported or retry later.",
        )
    return None


def create_serverless_lora_training_client(
    service: FiretitanServiceClient,
    *,
    base_model: str,
    rank: int,
    on_error: Callable[[str, str, BaseException], None] | None = None,
    **kwargs: Any,
) -> FiretitanTrainingClient:
    """Report a fixed launch hint before re-raising the SDK error.

    The hint goes to stderr, or to ``on_error(kind, message, exc)`` when given
    (see :func:`describe_serverless_start_error`).
    """
    try:
        return service.create_lora_training_client(base_model=base_model, rank=rank, **kwargs)
    except (APIStatusError, RequestFailedError) as exc:
        known = describe_serverless_start_error(exc)
        if known is not None:
            if on_error is None:
                print(known[1], file=sys.stderr, flush=True)
            else:
                on_error(*known, exc)
        raise


def setup_serverless_training(
    cfg,
    *,
    api_key,
    base_url,
    additional_headers,
    stack,
    close_session_on_exit=False,
    runtime: SFTRuntime | None = None,
):
    """Build the training + checkpoint handles for a serverless LoRA run.

    Returns ``(service, client, ckpt, session_id, max_seq_len)``. By default,
    both the service and internal control-plane client are registered on the
    provided ``stack`` (an ``ExitStack``), including when setup fails after the
    training session is reserved. With ``runtime``, use the caller's clients
    without closing either; the caller owns session retention and cleanup.
    Requires
    ``cfg.lora_rank > 0`` and a concrete ``cfg.max_seq_len`` (there is no training
    shape to resolve sequence length from on this path).

    With ``close_session_on_exit=True`` the stack also closes the training
    session at teardown, releasing the run's concurrent-run quota slot
    immediately. Opt in only when nothing later needs to resume from or promote
    this run's checkpoints — teardown runs on the crash path too, and a closed
    session ends that run's checkpoint lifecycle. This option cannot be used
    with a caller-owned runtime.
    """
    require_training_sdk()
    if cfg.lora_rank <= 0:
        raise ValueError(
            "serverless mode requires lora_rank > 0 (the pool is LoRA-only)."
        )
    if not cfg.max_seq_len:
        raise ValueError(
            "serverless mode requires Config.max_seq_len to be set "
            "(there is no training shape to resolve it from)."
        )
    if runtime is not None and close_session_on_exit:
        raise ValueError("caller-owned SFT runtime cannot close its session on exit")
    if runtime is None:
        service = FiretitanServiceClient(
            base_url=serverless_base_url(base_url),
            api_key=api_key,
            default_headers=additional_headers or None,
            managed_additional_headers=additional_headers,
        )
        stack.callback(service.close)
    else:
        runtime.check_active()
        service = runtime.service
    if close_session_on_exit:
        # Registered before model creation reserves the session, so a setup
        # failure still releases it; unwinds before ``service.close``.
        stack.callback(close_serverless_session, service)
    # This helper is shared by the serverless SFT and DPO recipes only. Opt the
    # holder in before model creation so create/retrieve and training futures
    # share the narrowly scoped capacity-409 retry policy.
    enable_serverless_supervised_409_retry(service)
    if runtime is not None:
        runtime.check_active()
    training_client = create_serverless_lora_training_client(
        service,
        base_model=cfg.base_model,
        rank=cfg.lora_rank,
        alpha=getattr(cfg, "lora_alpha", 32),
        **training_tier_kwargs(getattr(cfg, "training_tier", None)),
    )
    # The API gateway now returns run-scoped model ids
    # ("{run_id}:train:{seq}"). The owning CP TrainingSession remains on the
    # service holder and is the resource used for checkpoint list/promote.
    session_id = getattr(service, "training_session_id", None)
    if not session_id:
        raise RuntimeError(
            "serverless service did not expose a training_session_id; "
            "cannot resolve the training session id for checkpoint promotion."
        )
    client = ReconnectableClient.from_training_client(
        training_client,
        base_model=cfg.base_model,
        lora_rank=cfg.lora_rank,
        job_id=session_id,
        default_timeout=cfg.step_timeout or DEFAULT_TIMEOUT_S,
        service=service,
    )
    # Checkpoint list/promote use the session-scoped endpoints on the regular
    # gateway (not the serverless surface base_url). cp_client holds a persistent
    # sync httpx client, so register its close on teardown like the dedicated
    # path closes its service client.
    if runtime is None:
        cp_client = FireworksClient(
            api_key=api_key, base_url=gateway_root_url(base_url), additional_headers=additional_headers
        )
        stack.callback(cp_client.close)
    else:
        runtime.check_active()
        cp_client = runtime.checkpoint_client
    account_id = cp_client.account_id
    run_id = getattr(training_client, "run_id", None)
    ckpt = TrainingCheckpoints(
        client,
        ServerlessCheckpointClient(cp_client, account_id),
        trainer_id=session_id,
        log_path=cfg.log_path,
        lora_rank=cfg.lora_rank,
        serverless=True,
        current_run_id=run_id,
        **({"on_checkpoint_saved": runtime.checkpoint_saved} if runtime is not None else {}),
    )
    # Serverless checkpoints are namespaced under the run that saved them, so
    # another process continues this run with a fully qualified reference.
    logger.info(
        "Serverless training session %s, run %s. To continue from one of this "
        "run's checkpoints in a new process, pass "
        "init_from_checkpoint='%s/%s/<checkpoint>' with the same log_path.",
        session_id,
        run_id,
        account_id,
        run_id,
    )
    return service, client, ckpt, session_id, cfg.max_seq_len
