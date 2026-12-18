# Case study catalog

Runnable end-to-end notebooks in `case-studies/training/`. Each README has an
**"Is this you?"** block — match customer intent against that text first.

| Slug | Technique | Is this you? (summary) | Notebook(s) | Path variants |
|---|---|---|---|---|
| `sft_prompt_router` | SFT / classification | End-to-end fine-tuning on a gradeable classification task | `prompt_router_serverless.ipynb` (`prompt_router_dedicated.ipynb` used managed SFT and no longer runs) | serverless |
| `sft_cord_receipts` | Vision SFT | One right output shape (JSON, tags, codes) from examples; invoice/OCR/form extraction | `cord_receipt_sft_sdk.ipynb` (used managed SFT; no longer runs) | New runs: Training API SFT recipe |
| `dpo_style` | DPO | Accurate but wrong tone; easier to rank two answers than write the ideal one | `dpo_helpsteer3_sdk.ipynb` (used managed DPO; no longer runs) | New runs: Training API `dpo_loop` |
| `reasoning_rl` | GRPO | Objectively checkable answers; grader exists but no gold worked solutions | `rft_grpo_math.ipynb` (removed managed RFT; no longer runs) | New runs: Training API `training/examples/rl/deepmath/` |
| `embedding_support_search` | Contrastive embedding | RAG returns adjacent but wrong article; policy structure not in base model | `airbnb_policy_embedding.ipynb` | Training API `embedding_loop` |
| `agentic_rl_text2sql` | GRPO / serverless RL | Tool-calling agent (SQL, APIs); multi-turn rollouts with verifiable rewards | `sql_agent_rl_loop.ipynb` | serverless Training API |
| `multilora_fleet` | LoRA SFT / multi-LoRA serving | Many tenants or locales sharing one base model; per-tenant adapters served from a single deployment | `multilora_fleet.ipynb` (used managed SFT; no longer runs) | New runs: Training API SFT recipe |
| `grpo_countdown` | GRPO / serverless RL | Single-turn graded answers; Countdown task code on the serverless GRPO loop | `countdown_grpo.ipynb` | serverless (+ dedicated config-swap section) |

Cookbook table: [`case-studies/training/README.md`](https://github.com/fw-ai-external/cookbook/blob/main/case-studies/training/README.md#notebook-catalog).

## Implied method per slug

| Slug | Implied method | Typical path |
|---|---|---|
| `sft_prompt_router` | SFT | serverless Training API |
| `sft_cord_receipts` | SFT | Training API SFT recipe; the notebook used managed SFT and no longer runs |
| `dpo_style` | DPO | Training API `dpo_loop`; the notebook used managed DPO and no longer runs |
| `reasoning_rl` | RL (GRPO) | Training API `training/examples/rl/deepmath/`; `rft_grpo_math.ipynb` used the removed managed RFT and no longer runs |
| `embedding_support_search` | embedding fine-tune | Training API dedicated |
| `agentic_rl_text2sql` | RL (GRPO) | serverless Training API |
| `multilora_fleet` | SFT (LoRA) | Training API SFT recipe; the notebook used managed SFT and no longer runs |
| `grpo_countdown` | RL (GRPO) | serverless Training API |

## Match rules

1. Read the case study README **"Is this you?"** paragraph before recommending.
2. Prefer the closest **task shape**, not the buzzword (e.g. "routing" →
   `sft_prompt_router`, not embedding).
3. When two studies fit, pick the one with the closer data modality (vision vs
   text vs preferences vs verifiable reward).
4. When confidence is low or the domain is novel (finance, legal, etc.), use
   `interview-questions.md` and run the **completion gate** (Q1 + Q2 +
   follow-up), one question per turn.

## Handoff block for configure

After a match, record in the run manifest and tell the user:

```yaml
entry_skill: research
case_study: <slug>
cookbook_entry_tier: case_study
cookbook_entry_path: case-studies/training/<slug>
implied_method: sft | dpo | orpo | rft | igpo | distillation | embedding
suggested_path: serverless | training_api_dedicated
notebook: case-studies/training/<slug>/<notebook>.ipynb
readme: case-studies/training/<slug>/README.md
dataset_plan: ...
eval_plan: ...
```

Then hand off to **configure**. `suggested_path` is a recommendation, not the
final `workflow_path`; Configure always confirms its exact Q-path option. Do not
create jobs from research.
