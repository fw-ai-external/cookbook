#!/usr/bin/env python3
"""Train a skill into LoRA weights, promote the checkpoint, and load it on SMI.

Methods:
  sft  — serverless ``sft_loop`` on the pinned HF SFT rows
  opd  — on-policy distillation (skill in the frozen teacher prompt only)

Usage (from ``training/``)::

    export FIREWORKS_API_KEY=fw_...
    python -m training.examples.skill_to_weights.prepare_data --skills pep8
    python -m training.examples.skill_to_weights.train \\
        --skill pep8 --method sft --output-model-id skill-pep8-sft --deploy
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import shutil
from contextlib import ExitStack
from pathlib import Path

from . import common
from .deploy_smi import load_lora_serverless
from .grading import student_messages

logger = logging.getLogger(__name__)

STYLE_PROBES: dict[str, list[tuple[str, str, str, str]]] = {
    "pep8": [
        (
            "spacing",
            "Write a Python function that adds two numbers. Reply with one Python code block.",
            "def add(a, b):\n    return a + b",
            "def add(a,b):\n    return a+b",
        ),
        (
            "assignment",
            "Write a Python function returning the first item. Reply with one Python code block.",
            "def first(items):\n    value = items[0]\n    return value",
            "def first(items):\n    value=items[0]\n    return value",
        ),
    ],
    "caveman": [
        (
            "ceremony",
            "How do I list all Docker containers, including stopped ones?",
            "`docker ps -a`. Lists stopped containers too.",
            "Great question! To see all of your containers, including the stopped ones, you can run `docker ps -a`. Hope this helps!",
        ),
    ],
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from .specs import SPECS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill", required=True, choices=sorted(SPECS))
    p.add_argument("--method", required=True, choices=("sft", "opd"))
    p.add_argument("--output-model-id", required=True, help="Promote the trained adapter under this model id.")
    p.add_argument(
        "--deploy",
        dest="deploy",
        action="store_true",
        default=True,
        help="Load the promoted model onto SMI (default).",
    )
    p.add_argument("--no-deploy", dest="deploy", action="store_false", help="Promote only; skip SMI load-lora.")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--steps", type=int, default=common.TRAIN_STEPS)
    p.add_argument("--max-examples", type=int, default=None, help="Optional cap on SFT rows (smoke / cost control).")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--prompt-groups-per-step", type=int, default=common.BATCH_SIZE)
    p.add_argument("--completions-per-prompt", type=int, default=1)
    p.add_argument("--loss-scale", type=float, default=1.0)
    p.add_argument("--check", action="store_true", help="Free offline checks only; no session is opened.")
    return p.parse_args(argv)


def _materialize_sft_dataset(h: common.Harness, max_examples: int | None, steps: int) -> Path:
    src = h.sft_train_path
    dest = h.run_dir / "sft_train.jsonl"
    shutil.copy2(src, dest)
    if max_examples is not None:
        rows = [line for line in dest.read_text().splitlines() if line.strip()][:max_examples]
        dest.write_text("\n".join(rows) + ("\n" if rows else ""))
    unique, cycled = common.cycle_sft_dataset(dest, steps, common.BATCH_SIZE)
    print(f"sft dataset: {unique} unique rows cycled to {steps} steps x batch {common.BATCH_SIZE} -> {cycled}")
    return cycled


def run_sft(h: common.Harness, args: argparse.Namespace, runtime: common.SkillRuntime) -> dict:
    import training.recipes.sft_loop as sft_loop
    from training.utils import WandBConfig

    dataset = _materialize_sft_dataset(h, args.max_examples, args.steps)
    lr = args.learning_rate if args.learning_rate is not None else common.SFT_LEARNING_RATE
    cfg = sft_loop.Config(
        serverless=True,
        log_path=str(h.run_dir / "sft_log"),
        base_model=common.BASE_MODEL,
        tokenizer_model=common.TOKENIZER_MODEL,
        renderer_name=common.RENDERER_NAME,
        dataset=str(dataset),
        lora_rank=common.LORA_RANK,
        max_seq_len=common.MAX_SEQ_LEN,
        epochs=1,
        batch_size=common.BATCH_SIZE,
        learning_rate=lr,
        weight_decay=0.0,
        render_workers=1,
        output_model_id=args.output_model_id,
        wandb=WandBConfig(
            entity=os.environ.get("WANDB_ENTITY"),
            project="skill-to-weights-sft",
        ),
    )
    if args.check:
        print("check only: sft config built, nothing spent")
        return {"check": True}
    result = sft_loop.main(cfg, runtime=runtime)
    print(f"sft_loop finished: {result}")
    return {"result": result, "promoted_model_id": args.output_model_id}


def teacher_messages(h: common.Harness, prompt: str) -> list[dict]:
    return student_messages(prompt, h.skill.body, neutral_system=h.spec.neutral_system)


def check_teacher_signal(h: common.Harness, teacher, tokenizer, renderer) -> None:
    from training.utils.distillation.sampling import SampledCompletion, score_teacher_logprobs_with_sampling_client

    probes = STYLE_PROBES.get(h.spec.name, [])
    results = []
    for name, prompt, clean, messy in probes:
        shifts = []
        for text in (clean, messy):
            reply = f"```python\n{text}\n```" if h.spec.name == "pep8" else text
            tokens = list(tokenizer.encode(reply, add_special_tokens=False))
            per_prompt = []
            for messages in (
                student_messages(prompt, None, neutral_system=h.spec.neutral_system),
                teacher_messages(h, prompt),
            ):
                prompt_ids = list(renderer.build_generation_prompt(messages).to_ints())
                sample = SampledCompletion(
                    text="",
                    full_tokens=prompt_ids + tokens,
                    prompt_len=len(prompt_ids),
                    finish_reason="stop",
                    completion_len=len(tokens),
                    sampling_logprobs=None,
                )
                per_prompt.append(
                    score_teacher_logprobs_with_sampling_client(
                        teacher, prompt_ids, [sample], timeout=common.SAMPLING_TIMEOUT_S
                    )[0]
                )
            bare, skilled = per_prompt
            shifts.append(sum(s - b for b, s in zip(bare, skilled)) / len(tokens))
        result = {"probe": name, "clean_minus_messy_shift_per_token": shifts[0] - shifts[1]}
        results.append(result)
        print(
            f"teacher probe {name}: {result['clean_minus_messy_shift_per_token']:+.4f} logprob/token toward the skill",
            flush=True,
        )
    (h.run_dir / "teacher_probes.json").write_text(json.dumps(results, indent=2))
    if results and not any(row["clean_minus_messy_shift_per_token"] > 0 for row in results):
        raise RuntimeError("the skill moved the teacher toward the skill-following reply on no probe")


def promote_latest_opd(runtime: common.SkillRuntime, output_model_id: str, checkpoint_substr: str) -> str:
    from fireworks.training.sdk import FireworksClient

    fw = runtime.checkpoint_client
    assert isinstance(fw, FireworksClient)
    rows = [
        r
        for r in fw.list_training_session_checkpoints(runtime.service.training_session_name)
        if r.get("promotable") and checkpoint_substr in (r.get("checkpointName") or r.get("name") or "")
    ]
    if not rows:
        raise RuntimeError(f"no promotable checkpoint matching {checkpoint_substr!r}")
    target = max(rows, key=lambda r: r.get("createTime", ""))
    fw.promote_session_checkpoint(
        name=target["name"],
        output_model_id=output_model_id,
        base_model=common.BASE_MODEL,
    )
    resource = common.model_resource(output_model_id)
    print(json.dumps({"promoted_model": resource, "from_checkpoint": target["name"]}), flush=True)
    return resource


def run_opd(h: common.Harness, args: argparse.Namespace, runtime: common.SkillRuntime) -> dict:
    from fireworks.training import sdk
    from training.utils import DEFAULT_ADAM, log_metrics
    from training.utils.distillation import build_opd_datums, build_opd_prompt_group
    from training.utils.distillation.sampling import (
        completions_from_sample_response,
        score_teacher_logprobs_with_sampling_client,
    )
    from training.utils.metrics import forward_backward_metrics, optimizer_metrics
    from training.utils.serverless import create_serverless_lora_training_client
    from training.utils.timer import elapsed_timer, flush_timing

    tokenizer, renderer = common.load_tokenizer_and_renderer()
    rows = list(h.train_cases)
    if args.max_examples is not None:
        rows = rows[: args.max_examples]
    student_prompts = {
        row["id"]: renderer.build_generation_prompt(
            student_messages(row["prompt"], None, neutral_system=h.spec.neutral_system)
        )
        for row in rows
    }
    teacher_prompts = {
        row["id"]: renderer.build_generation_prompt(teacher_messages(h, row["prompt"])).to_ints() for row in rows
    }
    for row in rows:
        if h.skill.body in tokenizer.decode(list(student_prompts[row["id"]].to_ints())):
            raise RuntimeError("the skill text leaked into a student prompt")
    lr = args.learning_rate if args.learning_rate is not None else common.OPD_LEARNING_RATE
    print(
        f"opd: {args.steps} steps x {args.prompt_groups_per_step} prompts x "
        f"{args.completions_per_prompt} completions on {len(rows)} train cases"
    )
    if args.check:
        print("check only: opd prompts rendered, nothing spent")
        return {"check": True}

    sampling_params = sdk.SamplingParams(
        max_tokens=common.MAX_TOKENS,
        temperature=common.TEMPERATURE,
        stop=renderer.get_stop_sequences(),
    )
    adam = sdk.AdamParams(learning_rate=lr, **{**DEFAULT_ADAM, "weight_decay": 0.0})
    metrics_file = str(h.run_dir / "opd_metrics.jsonl")
    row_iterator = itertools.cycle(rows)
    trainer = create_serverless_lora_training_client(
        runtime.service, base_model=common.BASE_MODEL, rank=common.LORA_RANK
    )

    def snapshot_sampler(name: str):
        path = trainer.save_weights_for_sampler(name).result().path
        return common.open_sampler(runtime.service, path, tokenizer), path

    with ExitStack() as stack:
        teacher, teacher_path = snapshot_sampler(f"{h.spec.name}-teacher-step0")
        stack.callback(teacher.close)
        print(f"teacher snapshot: {teacher_path}", flush=True)
        check_teacher_signal(h, teacher, tokenizer, renderer)

        for step in range(1, args.steps + 1):
            batch = list(itertools.islice(row_iterator, args.prompt_groups_per_step))
            with elapsed_timer("weight_sync"):
                student, _ = snapshot_sampler(f"{h.spec.name}-student-{step:04d}")
            with elapsed_timer("rollout"):
                try:
                    futures = [
                        student.sample(
                            prompt=student_prompts[row["id"]],
                            num_samples=args.completions_per_prompt,
                            sampling_params=sampling_params,
                        )
                        for row in batch
                    ]
                    groups = []
                    for row, future in zip(batch, futures):
                        response = future.result(timeout=common.SAMPLING_TIMEOUT_S)
                        sampled = completions_from_sample_response(
                            student_prompts[row["id"]].to_ints(), response
                        )
                        teacher_lp = score_teacher_logprobs_with_sampling_client(
                            teacher, teacher_prompts[row["id"]], sampled, timeout=common.SAMPLING_TIMEOUT_S
                        )
                        groups.append(build_opd_prompt_group(sampled, teacher_lp))
                finally:
                    student.close()
            groups = [group for group in groups if group is not None]
            if not groups:
                logger.warning("[step %d] no scored samples; skipping update", step)
                continue
            datums, opd_metrics = build_opd_datums(groups, loss_scale=args.loss_scale)
            with elapsed_timer("fwd_bwd"):
                fwd_bwd = trainer.forward_backward(datums, "importance_sampling").result()
            with elapsed_timer("optim_step"):
                optim = trainer.optim_step(adam).result()
            metrics = flush_timing()
            metrics.update(forward_backward_metrics([fwd_bwd]))
            metrics.update(optimizer_metrics(optim))
            metrics.update({f"train/{k}": v for k, v in opd_metrics.items()})
            log_metrics(metrics, step=step, metrics_file=metrics_file)
            print(
                f"opd step {step}/{args.steps} | reverse KL {opd_metrics['opd_sampled_reverse_kl']:.4f} | "
                f"tokens {int(opd_metrics['opd_active_tokens'])}",
                flush=True,
            )

        final_name = f"{h.spec.name}-opd-final"
        final, final_path = snapshot_sampler(final_name)
        stack.callback(final.close)
        print(f"final student snapshot: {final_path}", flush=True)

    promoted = promote_latest_opd(runtime, args.output_model_id, final_name)
    return {"promoted_model": promoted, "promoted_model_id": args.output_model_id}


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    common.load_env()
    h = common.build_harness(args.skill, args.method, args.run_dir, skip_download=args.skip_download)
    common.preflight(h)

    promoted_model = None
    smi_status = "skipped"

    if args.check:
        # Build configs / prompts without opening a training session.
        runtime = common.SkillRuntime()
        try:
            out = run_sft(h, args, runtime) if args.method == "sft" else run_opd(h, args, runtime)
        finally:
            runtime.close()
        common.print_agent_summary(
            promoted_model=None, smi_status="check_only", method=args.method, skill=args.skill
        )
        return out

    runtime = common.SkillRuntime()
    try:
        if args.method == "sft":
            out = run_sft(h, args, runtime)
            promoted_model = common.model_resource(args.output_model_id)
        else:
            out = run_opd(h, args, runtime)
            promoted_model = out.get("promoted_model") or common.model_resource(args.output_model_id)
    finally:
        runtime.close()

    if args.deploy and promoted_model:
        try:
            promoted_model = load_lora_serverless(args.output_model_id)
            smi_status = "READY"
        except Exception as exc:  # noqa: BLE001
            smi_status = f"FAILED: {type(exc).__name__}: {exc}"
            print(smi_status, flush=True)
            raise
    elif not args.deploy:
        smi_status = "not_requested"

    (h.run_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "skill": args.skill,
                "method": args.method,
                "promoted_model": promoted_model,
                "smi_status": smi_status,
                "run_dir": str(h.run_dir),
            },
            indent=2,
        )
    )
    common.print_agent_summary(
        promoted_model=promoted_model, smi_status=smi_status, method=args.method, skill=args.skill
    )
    return {
        "promoted_model": promoted_model,
        "smi_status": smi_status,
        "run_dir": str(h.run_dir),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
