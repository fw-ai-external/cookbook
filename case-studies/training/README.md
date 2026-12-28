# Open Weight Room: training case studies

Small adapters can change how a model behaves. These studies show the training methods, the recorded outcomes, and the tradeoffs behind eight examples. Start with a notebook, inspect its evidence, then adapt the method to your own task.

| Study | Behavior | Method |
|---|---|---|
| [Caveman](sft_caveman/README.md) · [Read notebook](sft_caveman/caveman_sft.ipynb) | Teach concise answers without dropping the facts. | Supervised fine-tuning |
| [Humanizer](sft_humanizer/README.md) | Rewrite naturally while preserving details and leaving good writing alone. | Supervised fine-tuning |
| [E-vasion](lipogram_data/README.md) | Answer useful questions without the letter e. | Supervised fine-tuning followed by reinforcement learning |
| [Anti-slop](dpo_antislop/README.md) | See what preference optimization learns, and what a detector score misses. | Direct preference optimization and RL follow-up |
| [Taste](ui_design/README.md) | Compare visual design and functionality across a base model, a skill prompt, SFT and RL. | Recorded comparison with training source |
| [Ask Before Acting](rl_ask_before_acting/README.md) | Train a simulated agent to ask when an action needs clarification. | Reinforcement learning |
| [RAG distillation](sft_rag_distill_qwen36/README.md) · [Read notebook](sft_rag_distill_qwen36/rag_distill_walkthrough.ipynb) | Answer faithfully from English and Japanese documents in clean Japanese, on Qwen3.6-35B-A3B. | Supervised fine-tuning on filtered teacher answers |
| [Skill to weights](../../training/examples/skill_to_weights/README.md) | Move a skill file from the prompt into the weights (SFT or on-policy distillation), then promote and load onto SMI. | Supervised fine-tuning and on-policy distillation |

## Install

From the repository root, install the two projects together. The training
Cookbook can also be installed on its own.

```bash
uv pip install ./training './case-studies/training[notebooks]'
python -m fireworks_training_case_studies my-studies
```

The second command copies the installed wheel's notebooks, scripts and assets
to a new directory at `my-studies/case-studies/training/`. Work there or use the
checkout directly. Keep the original directory layout for shared imports.
The wheel excludes archives and test suites. Copy the matching ZIP from
the same revision into the workspace's `bundles/` before restoring a study.
Some notebooks need the full checkout for local example scripts or additional
dependencies listed in their study guide.

## Choose a starting point

Start with **Caveman** for a compact supervised fine-tuning workflow. Use **Humanizer** to study preservation and overediting, **E-vasion** for measurable output constraints, and **Anti-slop** to understand preference optimization and reward tradeoffs. **Taste** explores visual preference versus functionality. **Ask Before Acting** introduces behavior in simulated agent tasks. **Skill to weights** lives under [`examples/skill_to_weights`](../../training/examples/skill_to_weights/) (train → promote → SMI).

## Read the comparisons correctly

Recorded examples are saved model outputs, not new inference. Each study identifies its evaluation conditions; metrics from different datasets or checkpoints are not interchangeable. A shorter response, a higher detector score, or a preferred screenshot is not by itself proof of better task performance.

## Running the notebooks

Use these folders within the Fireworks cookbook and install its training dependencies. Open each notebook from its own directory. Review the data and recorded sections first. Paid training and inference are separate actions requiring your own account and explicit notebook settings. See each study’s guide for its available reproduction path.

The default notebook path restores bundled data and displays recorded results without an API key. Historical adapter identifiers are redacted; the bundles contain evidence, not downloadable or publicly served adapter weights. For optional live comparisons, supply models accessible to your own account. A configured key alone does not enable paid calls, and the notebooks do not provision an adapter automatically.

`common/` provides display helpers. `rl_lipogram/` preserves shared training code and earlier constraint experiments used by dependent studies.

## Download the data

Each featured study has [one versioned ZIP](bundles/README.md). Its first notebook cell verifies the bundle and restores the original files. Full repository checkouts already include the ZIPs; no API key is needed to unpack them. Training and evaluation splits remain separate inside each bundle.

## Study layout

Each featured folder has one README and one primary notebook. Training, data preparation, and evaluation scripts stay separate so they can be inspected and run independently. Study-specific tests live in `tests/`; shared data and display utilities live in `common/`. Upstream source and license notices remain in `sources/` or `skill/`.

## Notebook catalog

| Case study | Technique | Dataset | "Customer problem" | Open |
| --- | --- | --- | --- | --- |
| [sft_prompt_router](sft_prompt_router) | Text SFT / classification (Python SDK), dedicated + serverless | Prompt-Routing-Dataset | Route prompts to a small vs big model (multi-field classifier) | dedicated [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fw-ai-external/cookbook/blob/main/case-studies/training/sft_prompt_router/prompt_router_dedicated.ipynb) · serverless [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fw-ai-external/cookbook/blob/main/case-studies/training/sft_prompt_router/prompt_router_serverless.ipynb) |
| [sft_cord_receipts](sft_cord_receipts) | Vision SFT (Python SDK) | CORD receipts | Teach the model a new structured-output task | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fw-ai-external/cookbook/blob/main/case-studies/training/sft_cord_receipts/cord_receipt_sft_sdk.ipynb) |
| [dpo_style](dpo_style) | DPO (Python SDK) | HelpSteer3 | "Write the way we write" (style/quality preferences) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fw-ai-external/cookbook/blob/main/case-studies/training/dpo_style/dpo_helpsteer3_sdk.ipynb) |
| [reasoning_rl](reasoning_rl) | GRPO via Training API (the legacy managed RFT notebook no longer runs) | GSM8K | Improve step-by-step reasoning | [deepmath](../../training/examples/rl/deepmath/) |
| [embedding_support_search](embedding_support_search) | Contrastive embedding fine-tuning (`embedding_loop` recipe) | Airbnb Help Center scenarios | Retrieve the help article that *governs* a situation, not the one that sounds like it | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fw-ai-external/cookbook/blob/main/case-studies/training/embedding_support_search/airbnb_policy_embedding.ipynb) |
| [agentic_rl_text2sql](agentic_rl_text2sql) | Serverless tool-calling GRPO (Training API SDK) | BIRD text-to-SQL | Train a multi-turn tool-calling SQL agent; evaluate on unseen (out-of-distribution) databases | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fw-ai-external/cookbook/blob/main/case-studies/training/agentic_rl_text2sql/sql_agent_rl_loop.ipynb) |
| [sft_bfcl_toolcalls](sft_bfcl_toolcalls) | SFT on the Training API: serverless and dedicated compared (Python SDK) | xLAM function-calling-60k + xlam-irrelevance-7.5k, scored on BFCL V4 non-live | Fix tool-call emission/abstention on a public benchmark, not a metric we invented | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fw-ai-external/cookbook/blob/main/case-studies/training/sft_bfcl_toolcalls/bfcl_toolcall_sft.ipynb) |
| [multilora_fleet](multilora_fleet) | LoRA SFT + multi-LoRA serving (Python SDK) | MASSIVE (51 locales) | One deployment, a per-tenant specialist for every locale | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fw-ai-external/cookbook/blob/main/case-studies/training/multilora_fleet/multilora_fleet.ipynb) |
| [grpo_countdown](grpo_countdown) | Serverless non-agentic GRPO (Training API SDK) | TinyZero Countdown | Own the single-turn GRPO loop on serverless; same algorithm as a dedicated config swap | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fw-ai-external/cookbook/blob/main/case-studies/training/grpo_countdown/countdown_grpo.ipynb) |

## Offline checks

Restore the relevant data bundle before running study tests. From `case-studies/training/`, run the standard-library bundle checks with:

```bash
python -m unittest discover -s common/tests -p test_study_data.py -v
```

For an individual study, run its tests from that study directory after installing the dependencies its imports require. For example, after restoring Humanizer data and installing matplotlib, run `python -m unittest discover -s tests -p test_walkthrough.py -v`. Other suites use pytest; none of these commands starts paid training.
