# Archived examples (deprecated)

Kept importable for existing notebooks and scripts; not maintained as
references and scheduled for removal. Each entry is covered by a current
example:

| Archived | Covered by |
| --- | --- |
| `countdown/` (serverless text GRPO) | `rl/deepmath/train_deepmath_serverless.py`; the Countdown case study in `case-studies/training/grpo_countdown/` still imports it |
| `single_turn_token_in/` | `recipes/rl_loop.py` (token-in single-turn rollout is built in) |
| `vanilla_sampler.py` | `RolloutSetup.sampler`, injected by both RL recipes |
| `eval_protocol_chat/` | `rl/frozen_lake/` (Eval Protocol rollout processor) |
| `launchers/*.sh` (per-model runs) | the entry point's own CLI, documented in its README |

Do not add new code here.
