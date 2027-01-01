"""Example agent factories. The caller supplies the task and trusted grading code."""

from pathlib import Path

from training.utils.rl.agentic import Attempt, ModalAgent, Score, agent_rollouts


def hermes_rollouts(bridge, traces: Path, *, renderer_name: str, shaped: bool = False):
    """Adapt a Hermes bridge(row, destination, sample, shaped) coroutine."""

    async def agent(row, attempt: Attempt):
        async def sample(request, index):
            attempt.record("hermes_turn", index=index)
            turn = await attempt.chat(request["messages"], tools=request.get("tools"))
            return turn.message

        return await bridge(row, attempt.directory, sample, shaped)

    async def verify(row, grade, attempt):
        if grade is None:
            return None
        flags = []
        if grade["reward"] > 0 and not grade["passed"]:
            flags.append("positive_reward_without_pass")
        # Optional evidence supplied by the simulated personal-assistant bridge.
        if grade.get("attempts", 0) > 1:
            flags.append("multiple_writes")
        if grade.get("early", 0):
            flags.append("premature_check")
        if grade.get("invalid", 0):
            flags.append("invalid_action_or_audit_mismatch")
        return Score(grade["reward"], grade, tuple(flags))

    return agent_rollouts(
        agent, verify, traces=traces, renderer_name=renderer_name, max_turns=12
    )


def mini_swe_rollouts(app, image, check_patch, traces: Path, *, renderer_name: str):
    """The prepared image must have a clean Git checkout in /workspace."""

    def command(row):
        # Pass the instruction as argv, never interpolate it into shell source.
        return [
            "sh",
            "-ec",
            'mini-swe-agent --yolo --model=openai/policy --exit-immediately --task="$1"; '
            "git add -A && git diff --cached --binary HEAD > /tmp/candidate.patch",
            "agent",
            row["instruction"],
        ]

    agent = ModalAgent(
        app, image, command, artifacts=("/tmp/candidate.patch",), mini_swe=True
    )

    async def verify(row, files, attempt):
        # check_patch runs outside the agent sandbox. Never run the patch in the trainer.
        result = await check_patch(row, files["/tmp/candidate.patch"])
        if result is None:
            return None
        flags = []
        if result["reward"] > 0 and not result["clean_replay_passed"]:
            flags.append("reward_outcome_disagreement")
        if result["modified_tests"]:
            flags.append("test_changes")
        return Score(result["reward"], result, tuple(flags))

    return agent_rollouts(agent, verify, traces=traces, renderer_name=renderer_name)
