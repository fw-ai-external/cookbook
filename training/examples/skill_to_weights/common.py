"""Shared constants, harness, and serverless helpers for skill-to-weights."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .grading import (
    COMPLETION_BUDGET_FLOOR,
    MAX_TOKENS,
    KnownAnswer,
    Rubric,
    by_split,
    load_cases,
    load_skill,
    run_known_answer_gate,
)
from .prepare_data import DATA_DIR, download_file
from .specs import SkillSpec, get_spec

assert MAX_TOKENS >= COMPLETION_BUDGET_FLOOR

HERE = Path(__file__).resolve().parent
BASE_MODEL = "accounts/fireworks/models/glm-5p3-flash"
TOKENIZER_MODEL = "zai-org/GLM-5.3-Flash"
REASONING_EFFORT = "low"
RENDERER_NAME = "skill_to_weights/glm53_low"
TEMPERATURE = 1.0
DRAWS = 4
LORA_RANK = 16
MAX_SEQ_LEN = 16384
TRAIN_STEPS = 48
BATCH_SIZE = 4
SFT_LEARNING_RATE = 1e-4
OPD_LEARNING_RATE = 1e-5
SAMPLER_FANOUT = 8
SAMPLING_TIMEOUT_S = 900.0
INFERENCE_URL = "https://api.fireworks.ai/inference/v1"
API_ROOT = "https://api.fireworks.ai"


@dataclass
class Harness:
    spec: SkillSpec
    skill: Any
    cases: list[dict]
    train_cases: list[dict]
    test_cases: list[dict]
    rubric: Rubric
    known_answers: list[KnownAnswer]
    run_dir: Path
    sft_train_path: Path


def load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for path in (HERE.parents[1] / ".env", HERE.parents[2] / ".env", Path.cwd() / ".env"):
        load_dotenv(path)


def register_low_effort_renderer() -> None:
    from training.renderer import is_renderer_registered, register_renderer
    from training.renderer.glm5 import GLM53Renderer

    def _factory(tokenizer: Any, image_processor: Any = None) -> GLM53Renderer:
        del image_processor
        return GLM53Renderer(tokenizer, reasoning_effort=REASONING_EFFORT)

    if not is_renderer_registered(RENDERER_NAME):
        register_renderer(RENDERER_NAME, _factory)


register_low_effort_renderer()


def ensure_data(skill: str, *, skip_download: bool) -> tuple[Path, Path]:
    cases = DATA_DIR / skill / "cases.jsonl"
    sft = DATA_DIR / skill / "sft_train.jsonl"
    if skip_download:
        if not cases.is_file() or not sft.is_file():
            raise FileNotFoundError(
                f"--skip-download set but missing {cases} or {sft}; run prepare_data first"
            )
        return cases, sft
    download_file(f"{skill}/cases.jsonl", force=False)
    download_file(f"{skill}/sft_train.jsonl", force=False)
    return cases, sft


def build_harness(skill: str, method: str, run_dir: str | None, *, skip_download: bool) -> Harness:
    spec = get_spec(skill)
    cases_path, sft_path = ensure_data(skill, skip_download=skip_download)
    skill_obj = load_skill(HERE / spec.skill_path)
    cases = load_cases(cases_path)
    train_cases, test_cases = by_split(cases)
    if (len(train_cases), len(test_cases)) != (24, 16):
        raise ValueError(f"{skill}: expected 24/16 split, got {len(train_cases)}/{len(test_cases)}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = Path(run_dir) if run_dir else HERE / "runs" / f"{skill}-{method}-{stamp}"
    path.mkdir(parents=True, exist_ok=True)
    return Harness(
        spec=spec,
        skill=skill_obj,
        cases=cases,
        train_cases=train_cases,
        test_cases=test_cases,
        rubric=spec.rubric,
        known_answers=spec.known_answers,
        run_dir=path,
        sft_train_path=sft_path,
    )


def load_tokenizer_and_renderer() -> tuple[Any, Any]:
    from training.renderer import get_renderer
    from training.utils.tokenizers import load_tokenizer

    tokenizer = load_tokenizer(TOKENIZER_MODEL, base_model=BASE_MODEL)
    return tokenizer, get_renderer(RENDERER_NAME, tokenizer)


def inference_client() -> Any:
    from openai import OpenAI

    return OpenAI(api_key=os.environ["FIREWORKS_API_KEY"], base_url=INFERENCE_URL, timeout=600, max_retries=0)


def require_serverless_inference(*models: str) -> None:
    served = {row.id for row in inference_client().models.list().data}
    missing = [model for model in models if model and model not in served]
    if missing:
        raise RuntimeError(f"not on serverless inference: {missing}")


def preflight(h: Harness) -> None:
    if not os.environ.get("FIREWORKS_API_KEY"):
        raise RuntimeError("FIREWORKS_API_KEY is not set")
    for check in h.spec.extra_checks:
        check()
    client = inference_client() if h.rubric.needs_judge else None
    run_known_answer_gate(
        client,
        h.spec.judge_model,
        h.rubric,
        h.skill.body,
        h.known_answers,
        reasoning_effort=REASONING_EFFORT,
    )
    require_serverless_inference(BASE_MODEL, h.spec.judge_model or "")
    print(f"preflight ok: {h.spec.name}, {len(h.train_cases)} train / {len(h.test_cases)} test, run dir {h.run_dir}")


class SkillRuntime:
    """Caller-owned serverless session for training + optional post-train sampling."""

    def __init__(self) -> None:
        from fireworks.training.sdk import FiretitanServiceClient, FireworksClient
        from training.utils.serverless import serverless_base_url

        api_key = os.environ["FIREWORKS_API_KEY"]
        self.service = FiretitanServiceClient(api_key=api_key, base_url=serverless_base_url(API_ROOT))
        self.checkpoint_client = FireworksClient(api_key=api_key, base_url=API_ROOT)
        self.saved: list[str] = []

    def check_active(self) -> None:
        return None

    def checkpoint_saved(self, reference: str, cursor_path: Path) -> None:
        del cursor_path
        self.saved.append(reference)

    def close(self) -> None:
        from training.utils.serverless import close_serverless_session

        try:
            close_serverless_session(self.service)
        finally:
            self.service.close()
            self.checkpoint_client.close()


def trained_client(service: Any) -> Any:
    clients = list(getattr(service, "_training_clients", []))
    if len(clients) != 1:
        raise RuntimeError(f"expected one training client on the session, found {len(clients)}")
    return clients[0]


def open_sampler(service: Any, model_path: str, tokenizer: Any) -> Any:
    from fireworks.training.sdk import AdaptiveConcurrencyController

    return service.create_sampling_client(
        model_path=model_path,
        tokenizer=tokenizer,
        concurrency_controller=AdaptiveConcurrencyController(
            initial_window=SAMPLER_FANOUT, max_window=SAMPLER_FANOUT
        ),
    )


def cycle_sft_dataset(dataset: Path, steps: int, batch_size: int) -> tuple[int, Path]:
    import itertools

    rows = [line for line in dataset.read_text().splitlines() if line.strip()]
    total = steps * batch_size
    out = dataset.with_name(dataset.stem + f"-cycled-{steps}.jsonl")
    out.write_text("\n".join(itertools.islice(itertools.cycle(rows), total)) + "\n")
    return len(rows), out


def account_id() -> str:
    explicit = os.environ.get("FIREWORKS_ACCOUNT_ID")
    if explicit:
        return explicit
    import subprocess

    result = subprocess.run(
        ["firectl", "account", "get"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "set FIREWORKS_ACCOUNT_ID or install/login firectl "
            f"(firectl account get failed: {result.stderr.strip() or result.stdout.strip()})"
        )
    for line in result.stdout.splitlines():
        if "Name:" in line or "name:" in line:
            # accounts/<id>
            parts = line.split()
            for part in parts:
                if part.startswith("accounts/"):
                    return part.split("/", 1)[1]
        if line.strip().startswith("accounts/"):
            return line.strip().split("/", 1)[1]
    # Fallback: last non-empty token that looks like an account id
    raise RuntimeError(f"could not parse account id from firectl account get:\n{result.stdout}")


def model_resource(model_id: str, account: str | None = None) -> str:
    if model_id.startswith("accounts/"):
        return model_id
    return f"accounts/{account or account_id()}/models/{model_id}"


def print_agent_summary(*, promoted_model: str | None, smi_status: str, method: str, skill: str) -> None:
    print("--- agent summary ---", flush=True)
    print(f"skill: {skill}", flush=True)
    print(f"method: {method}", flush=True)
    print(f"promoted_model: {promoted_model or 'none'}", flush=True)
    print(f"smi_status: {smi_status}", flush=True)
    if promoted_model:
        print("inference: POST https://api.fireworks.ai/inference/v1/chat/completions", flush=True)
        print(f'  json: {{"model": "{promoted_model}", "messages": [...]}}', flush=True)
    print("--- end agent summary ---", flush=True)
