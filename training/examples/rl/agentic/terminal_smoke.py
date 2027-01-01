"""Offline integration smoke test. Only fixed, hard-coded actions run locally."""

import asyncio
import json
import os
import sys
import tempfile
import shutil
import argparse
from pathlib import Path
from types import SimpleNamespace as NS
from training.examples.rl.agentic.terminal import command, center, TRAJECTORY
from training.utils.rl.agentic.modal import _drive, _RELAY
from training.utils.rl.agentic import agent_rollouts, Score, Audit
from training.utils.rl.rollout.setup import RolloutSetup
from training.utils.rl.rollout.types import Rollout, rollout_to_prompt_group
from training.utils.tokenizers import load_tokenizer
from training.utils.rl.algorithm import dppo
from training.utils.rl.losses import combine_prompt_groups, has_reward_variance
import torch


async def agent(row, a):
    task = "Read numbers.txt and write the sum, as a single integer, to answer.txt"
    d = a.directory
    (d / "numbers.txt").write_text("7\n12\n")
    p = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "-c",
        _RELAY.read_text(),
        env=dict(
            PATH=str(Path(shutil.which("mini-swe-agent")).parent)
            + os.pathsep
            + os.defpath,
            HOME=str(d),
            TERM="dumb",
            LITELLM_LOCAL_MODEL_COST_MAP="True",
            NO_COLOR="1",
        ),
        cwd=d,
        stdout=-1,
        stdin=-1,
        limit=8388608,
    )

    async def send(data):
        p.stdin.write((json.dumps(data) + "\n").encode())
        await p.stdin.drain()

    try:
        cmd = command({"instruction": task}, 8)
        cmd = [arg.replace(TRAJECTORY, "trajectory.json") for arg in cmd]
        await send(
            dict(argv=cmd, mini_swe=True, artifacts=["answer.txt", "trajectory.json"])
        )
        files = await _drive(p.stdout, send, a, ("answer.txt", "trajectory.json"))
        if await p.wait():
            raise RuntimeError("mini-SWE relay failed")
        return files
    finally:
        if p.returncode is None:
            p.kill()
            await p.wait()


async def verify(row, files, a):
    status = json.loads(files["trajectory.json"])["info"]["exit_status"]
    print("exit", status, "answer", files["answer.txt"].strip(), flush=True)
    return Score(float(files["answer.txt"].strip() == "19"))


async def main(tokenizer, root):
    if not shutil.which("mini-swe-agent"):
        raise RuntimeError("Install mini-swe-agent==2.4.7 on PATH")
    tok = load_tokenizer(tokenizer, local_files_only=True)
    print("Attempts:", root)
    runs = []
    for i in range(2):
        cmds = iter(
            [
                "cat numbers.txt",
                f"echo {19 + i} > answer.txt",
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        )

        async def sample(tokens, **kw):
            c = next(cmds)
            t = f'Done.</think>Running command.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="bash">\n<｜DSML｜parameter name="command" string="true">{c}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>'
            out = tok.encode(t, add_special_tokens=False)
            return [
                NS(
                    full_tokens=tokens + out,
                    prompt_len=len(tokens),
                    sampling_logprobs=[-0.2] * len(out),
                    finish_reason="stop",
                )
            ]

        setup = RolloutSetup(
            NS(sample_with_prompt_tokens=sample),
            tok,
            tokenizer,
            {},
            2,
            "unused",
            "",
            "offline",
        )
        fn = agent_rollouts(
            agent, verify, traces=root, renderer_name="deepseek_v4", timeout=55
        )(setup)
        runs.append(await fn({"id": "sum"}, rollout_idx=i))
        assert runs[-1] and len(runs[-1].segments) == 3
    group = rollout_to_prompt_group(Rollout(runs), advantage_fn=center)
    if not Audit(root).track_filter(has_reward_variance)(group):
        raise RuntimeError("unexpected uniform group")
    b = combine_prompt_groups([group])
    conf = dppo.DPPOConfig(threshold=0.1)
    assert len(dppo.build_datums(b, conf)) == 6
    bias = torch.nn.Parameter(
        torch.zeros(1 + max(max(s.tokens) for run in runs for s in run.segments))
    )
    opt = torch.optim.Adam([bias], lr=1e-4, betas=(0.9, 0.95), eps=1e-10)
    pi = [
        torch.nn.functional.logsigmoid(
            1.50777
            + bias[
                torch.tensor(x.loss_fn_inputs["target_tokens"].data, dtype=torch.long)
            ]
        )
        for x in b.data
    ]
    loss, m = dppo.make_loss_fn(b, conf)(b.data, pi)
    loss.backward()
    assert torch.isfinite(loss) and bias.grad.norm() > 0
    opt.step()
    Audit(root).updated(1, (group,), ())
    print(
        "done",
        group.rewards,
        group.advantages,
        sum(sum(s.loss_mask) for run in runs for s in run.segments),
        float(bias.grad.norm()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer", required=True, help="Local DeepSeek V4 tokenizer directory"
    )
    args = parser.parse_args()
    asyncio.run(main(args.tokenizer, Path(tempfile.mkdtemp(prefix="terminal-rl-"))))
