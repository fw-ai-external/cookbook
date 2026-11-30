"""One dedicated-shape optimizer update, with a numerical smoke check.

Run from the cookbook root with ``python -m training.examples.dimuon.train --help``.
This example uses the SDK directly to demonstrate its optimizer contract.
"""

from __future__ import annotations

import argparse
import json
import math
import logging
from typing import Literal
from contextlib import closing

from fireworks.training import sdk


def train_step(
    client: sdk.FiretitanTrainingClient,
    tokens: list[int],
    learning_rate: float,
    optimizer: Literal["default", "adamw", "dimuon"] = "default",
) -> dict[str, float]:
    """Run forward/backward -> optimizer step and verify the model changed."""
    if len(tokens) < 2:
        raise ValueError("The smoke text must produce at least two tokens")
    datum = sdk.Datum(
        model_input=sdk.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": tokens[1:],
            "weights": [1.0] * (len(tokens) - 1),
        },
    )
    backward = client.forward_backward([datum], "cross_entropy").result()
    params_type = sdk.DimuonParams if optimizer == "dimuon" else sdk.AdamParams
    step = client.optim_step(
        optim_params=params_type(
            learning_rate=learning_rate, beta1=0.9, grad_clip_norm=1.0
        ),
        emit_grad_norm_metrics="basic",
    ).result()
    after = client.forward([datum], "cross_entropy").result()
    before_scores = backward.loss_fn_outputs[0]["logprobs"].data
    after_scores = after.loss_fn_outputs[0]["logprobs"].data
    if not before_scores or len(before_scores) != len(after_scores):
        raise RuntimeError("Trainer returned inconsistent token scores")
    if not all(math.isfinite(value) for value in [*before_scores, *after_scores]):
        raise RuntimeError("Optimizer smoke produced non-finite token scores")
    for result in (backward, step, after):
        if not all(math.isfinite(value) for value in (result.metrics or {}).values()):
            raise RuntimeError("Optimizer smoke produced non-finite metrics")
    delta = max(abs(a - b) for a, b in zip(before_scores, after_scores, strict=True))
    if delta == 0:
        raise RuntimeError("Token scores did not change after the optimizer update")
    return {"max_logprob_delta": delta, **(step.metrics or {})}


def run(
    *,
    base_model: str,
    training_shape: str,
    rank: int,
    tokenizer_model: str | None = None,
    trainer_job_id: str | None = None,
    learning_rate: float = 1e-3,
    optimizer: Literal["default", "adamw", "dimuon"] = "default",
    text: str = "The capital of France is Paris. The capital of Japan is Tokyo.",
) -> dict[str, float]:
    """Provision or attach, create a model, train once, and close."""
    if optimizer not in ("default", "adamw", "dimuon"):
        raise ValueError("optimizer must be default, adamw, or dimuon")
    if rank <= 0:
        raise ValueError("rank must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(
            "learning_rate must be finite and positive for the smoke check"
        )
    provision_kwargs = {}
    if optimizer == "dimuon":
        provision_kwargs["optimizer"] = sdk.DimuonOptimizerConfig()
    elif optimizer == "adamw":
        provision_kwargs["optimizer"] = sdk.AdamOptimizerConfig()
    with closing(
        sdk.FiretitanServiceClient.from_firetitan_config(
            base_model=base_model,
            training_shape_id=training_shape,
            trainer_job_id=trainer_job_id,
            tokenizer_model=tokenizer_model,
            max_lora_rank=rank,
            learning_rate=learning_rate,
            **provision_kwargs,
            cleanup_trainer_on_close=True,
            create_deployment=False,
        )
    ) as service:
        client = service.create_lora_training_client(
            base_model,
            rank=rank,
        )
        logging.info(
            "Testing optimizer=%s on trainer %s", optimizer, service.trainer_job_id
        )
        tokens = client.get_tokenizer().encode(text, add_special_tokens=False)
        return train_step(client, tokens, learning_rate, optimizer)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument(
        "--training-shape",
        required=True,
        help="Compatible LoRA shape; prefer an immutable version",
    )
    parser.add_argument(
        "--rank",
        required=True,
        type=int,
        help="LoRA rank supported by the dedicated shape",
    )
    parser.add_argument("--tokenizer-model")
    parser.add_argument(
        "--trainer-job-id", help="Attach to an existing compatible trainer"
    )
    parser.add_argument(
        "--optimizer",
        choices=["default", "adamw", "dimuon"],
        default="default",
        help="default omits optimizer selection and uses AdamW",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
