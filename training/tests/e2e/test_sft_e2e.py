"""Train two SFT steps on a dedicated trainer without a deployment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.recipes.sft_loop import Config, main
from training.utils import TrainerConfig


@pytest.mark.e2e
@pytest.mark.timeout(3600)
class TestSFTE2E:
    def test_sft_trains_several_steps(
        self,
        tmp_path: Path,
        sdk_managers,
        e2e_model,
        e2e_tokenizer_model,
        e2e_training_shape,
        port_lora_rank,
        custom_image_tag,
    ) -> None:
        dataset = tmp_path / "train.jsonl"
        with dataset.open("w", encoding="utf-8") as stream:
            for i in range(2):
                messages = [
                    {"role": "user", "content": f"What is {i} times 2?"},
                    {"role": "assistant", "content": f"The answer is {i * 2}."},
                ]
                stream.write(json.dumps({"messages": messages}) + "\n")

        metrics = main(
            Config(
                log_path=str(tmp_path / "logs"),
                base_model=e2e_model,
                dataset=str(dataset),
                tokenizer_model=e2e_tokenizer_model,
                epochs=1,
                batch_size=1,
                lora_rank=port_lora_rank,
                dcp_save_interval=0,
                save_final_checkpoint=False,
                trainer=TrainerConfig(
                    training_shape_id=e2e_training_shape,
                    custom_image_tag=custom_image_tag,
                ),
            )
        )

        assert metrics["job_id"]
        assert metrics["steps"] == 2
