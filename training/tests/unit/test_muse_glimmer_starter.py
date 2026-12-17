import json
import shlex
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import fireworks
import fireworks.training.sdk as sdk
import httpx
import pytest
from fireworks.training.sdk import APIStatusError

import training.utils.serverless as serverless
from training.examples.sft import muse_glimmer_starter as starter


def test_promotion_deadline_is_end_of_dec_7_pacific():
    assert starter.promotion_active(datetime(2026, 12, 8, 7, 59, tzinfo=timezone.utc))
    assert not starter.promotion_active(datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc))


def test_serverless_names_include_a_promoted_model():
    assert starter._serverless_model_id("router-v1") == "muse-starter-sl-router-v1"
    assert starter.parse_args(["launch", "--surface", "serverless", "--no-promote"]).no_promote


def test_muse_configuration_matches_skill():
    assert starter.BASE_MODEL == "accounts/fireworks/models/muse-glimmer-30b"
    assert starter.TOKENIZER_MODEL == "meta-models/Muse-Glimmer-30B"
    assert starter.RENDERER_NAME == "muse_glimmer"


def test_glm_model_uses_its_own_base_model_tokenizer_and_names():
    glm = starter.MODELS["glm-5p3-flash"]
    assert glm["base_model"] == "accounts/fireworks/models/glm-5p3-flash"
    assert glm["tokenizer"] == "zai-org/GLM-5.3-Flash"
    assert glm["renderer"] == "glm53_flash"
    assert starter._serverless_model_id("router-v1", "glm-5p3-flash") == "glm-starter-sl-router-v1"
    assert starter.parse_args(["launch"]).model == "muse-glimmer-30b"
    assert starter.parse_args(["launch", "--model", "glm-5p3-flash"]).model == "glm-5p3-flash"


def test_glm_has_no_promotion_and_launches_without_allow_paid():
    before_deadline = datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert starter.promotion_active(before_deadline, model="muse-glimmer-30b")
    assert not starter.promotion_active(before_deadline, model="glm-5p3-flash")


def test_glm_launch_passes_the_gate_after_the_muse_promotion_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    class Connected(Exception):
        pass

    def connect() -> NoReturn:
        raise Connected

    monkeypatch.setattr(starter, "_now", lambda: datetime(2026, 12, 9, tzinfo=timezone.utc))
    monkeypatch.setattr(starter, "_connect", connect)
    with pytest.raises(SystemExit, match="promotion has ended"):
        starter.cmd_launch_serverless(_launch_args())
    # GLM has no promotion, so launch goes past the gate without --allow-paid.
    with pytest.raises(Connected):
        starter.cmd_launch_serverless(_launch_args("--model", "glm-5p3-flash"))


def test_glm_plan_names_the_glm_base_model(monkeypatch, capsys):
    monkeypatch.setattr(starter, "_connect", lambda: (SimpleNamespace(), "acme"))
    args = starter.parse_args(["plan", "--model", "glm-5p3-flash", "--run-id", "r1"])
    assert starter.cmd_plan(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["base_model"] == "accounts/fireworks/models/glm-5p3-flash"
    assert plan["promotion"]["active"] is False
    assert plan["resources"]["promoted_model"] == "accounts/acme/models/glm-starter-sl-r1"
    assert plan["cost"]["training"].startswith("paid")


def test_glm_plan_reports_the_free_tier(monkeypatch, capsys):
    monkeypatch.setenv("FIREWORKS_TRAINING_TIER", "free")
    monkeypatch.setattr(starter, "_connect", lambda: (SimpleNamespace(), "acme"))
    assert starter.cmd_plan(starter.parse_args(["plan", "--model", "glm-5p3-flash", "--run-id", "r1"])) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "live rate" not in plan["promotion"]["note"]
    cost = plan["cost"]
    assert cost["training"] == "$0 (free tier)"
    assert cost["training_tier"] == "free"
    assert cost["evaluation_sampling"] == "$0 on the free tier"
    assert "RL" not in cost["excluded"]


def test_training_cost_line_without_the_free_tier(monkeypatch):
    monkeypatch.delenv("FIREWORKS_TRAINING_TIER", raising=False)
    before = datetime(2026, 12, 8, 7, 59, tzinfo=timezone.utc)
    after = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    assert starter.training_cost_line("muse-glimmer-30b", before) == "$0 (promotional)"
    assert starter.training_cost_line("muse-glimmer-30b", after).startswith("paid")
    assert starter.training_cost_line("glm-5p3-flash", before).startswith("paid")


def test_free_tier_needs_the_exact_value_and_a_covered_model(monkeypatch):
    monkeypatch.setenv("FIREWORKS_TRAINING_TIER", "FREE")
    assert starter.training_cost_line("glm-5p3-flash").startswith("paid")
    assert "launch will fail" in starter.training_tier_line("glm-5p3-flash")
    monkeypatch.setenv("FIREWORKS_TRAINING_TIER", "free")
    assert starter.training_cost_line("glm-5p3-flash") == "$0 (free tier)"
    assert not starter.free_tier_requested("muse-glimmer-30b")
    assert "will be refused" in starter.training_tier_line("muse-glimmer-30b")
    monkeypatch.setenv("FIREWORKS_TRAINING_TIER", "paid")
    assert starter.training_tier_line("glm-5p3-flash") == "paid"


def test_glm_resume_command_keeps_the_model(monkeypatch):
    monkeypatch.delenv("FIREWORKS_TRAINING_TIER", raising=False)
    args = _launch_args("--model", "glm-5p3-flash")
    progress = starter._Progress(2, f"{RUN_REF}/starter-step-2")
    resumed = starter.parse_args(shlex.split(starter._stopped_message(args, progress).splitlines()[-1])[3:])
    assert resumed.model == "glm-5p3-flash"


def test_free_resume_command_keeps_the_free_tier(monkeypatch):
    monkeypatch.setenv("FIREWORKS_TRAINING_TIER", "free")
    args = _launch_args("--model", "glm-5p3-flash")
    command = starter._stopped_message(args, starter._Progress(2, f"{RUN_REF}/starter-step-2")).splitlines()[-1]
    argv = shlex.split(command)
    assert argv[0] == "FIREWORKS_TRAINING_TIER=free"
    assert starter.parse_args(argv[4:]).model == "glm-5p3-flash"


def test_defaults_are_a_small_first_run():
    args = starter.parse_args(["launch"])
    assert args.surface == "serverless"
    assert args.epochs == 1
    assert args.lora_rank == 8


def test_serverless_plan_prints_every_resolved_training_default(monkeypatch, capsys):
    monkeypatch.setattr(starter, "_connect", lambda: (SimpleNamespace(), "acme"))
    args = starter.parse_args(["plan", "--surface", "serverless"])
    assert starter.cmd_plan(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "deletes the session after a successful promotion, Ctrl-C or an error" in plan["resources"]["note"]
    params = plan["parameters"]
    assert params["train_on"] == "last_assistant_turn"
    assert params["loss"] == "cross_entropy"
    assert params["optimizer"] == {
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-8,
        "weight_decay": 0.0,
        "grad_clip_norm": 1.0,
    }
    assert params["emit_grad_norm_metrics"] is True
    assert params["lora_alpha"] == starter.LORA_ALPHA
    assert params["lora_targets"] == starter.LORA_TARGETS


def test_serverless_prepare_splits_the_users_file(tmp_path):
    rows = [{"messages": [{"role": "user", "content": f"q{i}"},
                          {"role": "assistant", "content": json.dumps({"route": "small model"})}]}
            for i in range(10)]
    data = tmp_path / "data.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    args = starter.parse_args(["prepare", "--run-id", "r", "--file", str(data), "--n-eval", "3",
                               "--log-path", str(tmp_path / "run")])
    run_dir, train_ex, eval_ex, _, _, report = starter._prepare(args)
    assert (len(train_ex), len(eval_ex)) == (7, 3)
    assert report["source"] == str(data)
    holdout = {json.loads(line)["messages"][0]["content"] for line in (run_dir / "holdout.jsonl").read_text().splitlines()}
    train = {json.loads(line)["messages"][0]["content"] for line in (run_dir / "train.jsonl").read_text().splitlines()}
    assert not holdout & train
    assert len(starter._messages(rows[0], False)) == 1


def test_serverless_prepare_requires_a_file():
    with pytest.raises(SystemExit):
        starter._prepare(starter.parse_args(["prepare", "--run-id", "r"]))


def test_score_uses_json_keys_when_the_answer_is_json():
    ok, fields = starter._score('Sure: {"route": "big model", "math": true}', '{"route": "big model", "math": true}')
    assert ok and fields == {"route": True, "math": True}
    ok, fields = starter._score('{"route": "small model"}', '{"route": "big model", "math": true}')
    assert not ok and fields == {"route": False, "math": False}
    assert starter._score("  Paris ", "Paris") == (True, {})
    ok, fields = starter._score('{"route": "big model"}', '{"route": "big model", "note": null}')
    assert not ok and fields == {"route": True, "note": False}


def test_parse_json_tolerates_prose():
    assert starter._parse_json('Sure: {"route": "big model"} done') == {"route": "big model"}
    assert starter._parse_json("no json") == {}


def test_missing_key_never_asks_for_chat(monkeypatch):
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        starter._connect()
    message = str(exc.value)
    assert "https://app.fireworks.ai/settings/users/api-keys" in message
    assert "Never paste it into chat" in message


def test_rejected_key_exits_with_advice_not_a_traceback(monkeypatch):
    import fireworks
    import httpx

    response = httpx.Response(401, request=httpx.Request("GET", "https://api.fireworks.ai/v1/accounts"))

    class Rejecting:
        accounts = SimpleNamespace(
            list=lambda **_: (_ for _ in ()).throw(fireworks.AuthenticationError("invalid", response=response, body=None))
        )

    monkeypatch.setenv("FIREWORKS_API_KEY", "not-a-real-key")
    monkeypatch.delenv("FIREWORKS_ACCOUNT_ID", raising=False)
    monkeypatch.setattr(fireworks, "Fireworks", lambda **_: Rejecting())
    with pytest.raises(SystemExit) as exc:
        starter._connect()
    assert str(exc.value) == "Fireworks refused the request (HTTP 401). The API key was not accepted. Check FIREWORKS_API_KEY."


def test_input_validation_reports_bad_rows_without_dropping(tmp_path):
    f = tmp_path / "t.jsonl"
    good = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "{}"}]}
    bad = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}]}
    not_list = {"messages": "hi"}
    not_dict = {"messages": [{"role": "user", "content": "hi"}, "oops"]}
    f.write_text("\n".join(json.dumps(r) for r in (good, bad, good, not_list, not_dict)) + "\n")
    rows, problems = starter._validate_chat_jsonl(f)
    assert rows == 5
    assert problems == [
        "line 2: last message is not a non-empty assistant reply",
        "line 4: messages is not a non-empty list of objects",
        "line 5: messages is not a non-empty list of objects",
    ]


@pytest.mark.parametrize("argv", [["upload"], ["watch"], ["launch", "--surface", "managed"]])
def test_retired_commands_fail_before_connecting(argv, monkeypatch):
    def unexpected_connect():
        pytest.fail("retired commands must fail before contacting Fireworks")
    monkeypatch.setattr(starter, "_connect", unexpected_connect)
    with pytest.raises(SystemExit) as exc:
        starter.main(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize("status,expected", [(200, 0), (404, 0), (403, 1)])
def test_cleanup_only_deletes_the_promoted_model(monkeypatch, capsys, status, expected):
    def delete(model_id):
        assert model_id == "muse-starter-sl-r"
        response = httpx.Response(status, request=httpx.Request("DELETE", "https://api.fireworks.ai/model"))
        if status == 404:
            raise fireworks.NotFoundError("not found", response=response, body=None)
        if status == 403:
            raise fireworks.PermissionDeniedError("denied", response=response, body=None)

    client = SimpleNamespace(models=SimpleNamespace(delete=delete))
    monkeypatch.setattr(starter, "_connect", lambda: (client, "acme"))
    assert starter.cmd_cleanup(starter.parse_args(["cleanup", "--run-id", "r"])) == expected
    out = capsys.readouterr()
    if status == 404:
        assert "does not exist" in out.out
    if status == 403:
        assert "FAILED to delete model" in out.err


@pytest.mark.parametrize(
    "model,model_id,base_model",
    [
        ("muse-glimmer-30b", "muse-starter-sl-r1", "accounts/fireworks/models/muse-glimmer-30b"),
        ("glm-5p3-flash", "glm-starter-sl-r1", "accounts/fireworks/models/glm-5p3-flash"),
    ],
)
def test_promote_tuned_uses_the_chosen_models_base_and_prefix(
    monkeypatch: pytest.MonkeyPatch, model: str, model_id: str, base_model: str
) -> None:
    promoted: list[dict[str, str]] = []

    class FakeFireworksClient:
        def __init__(self, **_kwargs: str) -> None:
            pass

        def list_training_session_checkpoints(self, session: str) -> list[dict[str, object]]:
            assert session == "accounts/acme/trainingSessions/ts-1"
            return [
                {"name": "ckpt-old", "checkpointName": "starter-tuned-a", "promotable": True, "createTime": "1"},
                {"name": "ckpt-new", "checkpointName": "starter-tuned-b", "promotable": True, "createTime": "2"},
                {"name": "ckpt-base", "checkpointName": "starter-base", "promotable": True, "createTime": "3"},
            ]

        def promote_session_checkpoint(self, **kwargs: str) -> None:
            promoted.append(kwargs)

    monkeypatch.setenv("FIREWORKS_API_KEY", "test-key")
    monkeypatch.setattr(sdk, "FireworksClient", FakeFireworksClient)
    service = SimpleNamespace(training_session_name="accounts/acme/trainingSessions/ts-1")
    name = starter._promote_tuned(service, "acme", "r1", model)
    assert name == f"accounts/acme/models/{model_id}"
    assert promoted == [{"name": "ckpt-new", "output_model_id": model_id, "base_model": base_model}]


RUN_REF = "acme/run-" + "0" * 32
NEXT_RUN_REF = "acme/run-" + "1" * 32


def _done(value=None):
    return SimpleNamespace(result=lambda: value)


class _FakeTrainer:
    """A serverless LoRA training client that records what the starter asks of it."""

    def __init__(self, run_ref=RUN_REF, fail_on_call=None, fail_load=False):
        self.run_ref = run_ref
        self.fail_on_call = fail_on_call
        self.fail_load = fail_load
        self.batches = []
        self.events = []

    def forward_backward(self, batch, loss_fn):
        if len(self.batches) + 1 == self.fail_on_call:
            raise RuntimeError("trainer went away")
        self.batches.append(list(batch))
        self.events.append("train")
        return _done(SimpleNamespace(metrics={"loss:sum": 2.0, "response_tokens": 4.0}))

    def optim_step(self, adam, emit_grad_norm_metrics):
        return _done(SimpleNamespace(metrics={"grad_norm": 1.0}))

    def save_state(self, name):
        self.events.append(f"save_state:{name}")
        return _done(SimpleNamespace(path=f"{self.run_ref}/{name}"))

    def save_weights_for_sampler(self, name):
        self.events.append(f"sampler:{name}")
        return _done(SimpleNamespace(path=f"{self.run_ref}/{name}"))

    def load_state_with_optimizer(self, path):
        self.events.append(f"load:{path}")
        if self.fail_load:
            raise RuntimeError("session expired")
        return _done()


def _launch_args(*extra):
    return starter.parse_args(["launch", "--surface", "serverless", "--run-id", "r1", "--file", "data.jsonl",
                               "--batch-size", "2", "--dcp-save-interval", "2", *extra])


def test_serverless_checkpoint_interval_defaults_to_20(monkeypatch, capsys):
    args = starter.parse_args(["launch", "--surface", "serverless"])
    assert (args.dcp_save_interval, args.init_from_checkpoint) == (20, None)
    monkeypatch.setattr(starter, "_connect", lambda: (SimpleNamespace(), "acme"))
    assert starter.cmd_plan(starter.parse_args(["plan", "--surface", "serverless"])) == 0
    assert json.loads(capsys.readouterr().out)["parameters"]["dcp_save_interval"] == 20
    with pytest.raises(SystemExit, match="dcp-save-interval"):
        starter.cmd_launch_serverless(_launch_args("--dcp-save-interval", "-1", "--allow-paid"))


def test_training_saves_and_logs_a_checkpoint_every_interval(tmp_path):
    trainer, progress = _FakeTrainer(), starter._Progress()
    with (tmp_path / "metrics.jsonl").open("w") as log:
        assert starter._train(trainer, list(range(10)), _launch_args(), log, progress) == 5
    assert [e for e in trainer.events if e != "train"] == ["save_state:starter-step-2", "save_state:starter-step-4"]
    assert (progress.step, progress.checkpoint, progress.checkpoint_step) == (5, f"{RUN_REF}/starter-step-4", 4)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert {"step": 4, "checkpoint": f"{RUN_REF}/starter-step-4"} in rows


def test_a_resumed_run_replays_the_batch_order_and_skips_finished_steps(tmp_path):
    full, resumed = _FakeTrainer(), _FakeTrainer()
    with (tmp_path / "metrics.jsonl").open("w") as log:
        starter._train(full, list(range(10)), _launch_args(), log, starter._Progress())
        progress = starter._Progress(2, f"{RUN_REF}/starter-step-2")
        assert starter._train(resumed, list(range(10)), _launch_args(), log, progress) == 5
    assert resumed.batches == full.batches[2:]
    assert [e for e in resumed.events if e != "train"] == ["save_state:starter-step-4"]


def test_checkpoint_step_accepts_only_the_reference_a_run_prints():
    assert starter._checkpoint_step(f"{RUN_REF}/starter-step-20") == 20
    assert starter._checkpoint_step(f" {RUN_REF}/starter-step-7-a1b2 ") == 7
    for bad in (
        "starter-step-20",
        f"{RUN_REF}/step-20",
        # A sampler checkpoint has no optimizer state, so it cannot resume a run.
        f"{RUN_REF}/starter-tuned",
        f"{RUN_REF}/starter-step-20x",
        "acme/run-1/starter-step-20",
        "acme/foo/starter-step-20",
        f"a/{RUN_REF}/starter-step-20",
        "Acme/run-" + "0" * 32 + "/starter-step-20",
    ):
        with pytest.raises(SystemExit, match="--init-from-checkpoint"):
            starter._checkpoint_step(bad)


def test_the_resume_command_reproduces_every_setting(monkeypatch):
    monkeypatch.delenv("FIREWORKS_TRAINING_TIER", raising=False)
    # Every flag differs from its default, so a flag the command drops fails the comparison.
    args = _launch_args("--learning-rate", "2e-05", "--n-train", "8", "--n-eval", "7", "--seed", "3", "--epochs", "2",
                        "--lora-rank", "16", "--max-seq-len", "4096", "--max-eval-tokens", "512",
                        "--log-path", "runs/my run", "--allow-paid", "--no-promote")
    progress = starter._Progress(2, f"{RUN_REF}/starter-step-2")
    progress.step = 3
    message = starter._stopped_message(args, progress)
    assert message.startswith("The run stopped after step 3. To continue from its step-2 checkpoint")
    # Users sample whatever reference they are given, so the message says this one cannot be.
    assert "it resumes training only and cannot be sampled" in message.splitlines()[0]
    argv = shlex.split(message.splitlines()[-1])
    assert argv[:4] == ["python", "-m", "examples.sft.muse_glimmer_starter", "launch"]
    resumed = starter.parse_args(argv[3:])
    assert resumed.init_from_checkpoint == f"{RUN_REF}/starter-step-2"
    assert {k: v for k, v in vars(resumed).items() if k != "init_from_checkpoint"} == {
        k: v for k, v in vars(args).items() if k != "init_from_checkpoint"
    }
    assert "without a checkpoint" in starter._stopped_message(args, starter._Progress(1))


def test_a_resumed_run_saves_its_starting_point_in_its_own_session(tmp_path, capsys):
    trainer = _FakeTrainer(NEXT_RUN_REF)
    progress = starter._Progress(2, f"{RUN_REF}/starter-step-2")
    with (tmp_path / "metrics.jsonl").open("w") as log:
        starter._resume(trainer, f"{RUN_REF}/starter-step-2", progress, log)
    assert trainer.events == [f"load:{RUN_REF}/starter-step-2", "save_state:starter-step-2"]
    assert (progress.step, progress.checkpoint, progress.checkpoint_step) == (2, f"{NEXT_RUN_REF}/starter-step-2", 2)
    assert json.loads((tmp_path / "metrics.jsonl").read_text()) == {
        "resumed_from": f"{RUN_REF}/starter-step-2",
        "step": 2,
        "checkpoint": f"{NEXT_RUN_REF}/starter-step-2",
    }

    failed = starter._Progress(2, f"{RUN_REF}/starter-step-2")
    with (tmp_path / "metrics.jsonl").open("w") as log, pytest.raises(RuntimeError, match="session expired"):
        starter._resume(_FakeTrainer(fail_load=True), f"{RUN_REF}/starter-step-2", failed, log)
    assert "launch again without --init-from-checkpoint" in capsys.readouterr().err
    # The stop message must not offer the checkpoint the trainer just rejected.
    message = starter._stopped_message(_launch_args(), failed)
    assert "--init-from-checkpoint" not in message and "launch again to start over" in message


class _FakeRenderer:
    def build_supervised_example(self, messages, train_on_what):
        return SimpleNamespace(to_ints=lambda: [1, 2, 3]), SimpleNamespace(tolist=lambda: [0.0, 1.0, 1.0])

    def build_generation_prompt(self, messages):
        return SimpleNamespace(to_ints=lambda: [1, 2])

    def get_stop_sequences(self):
        return []

    def parse_response(self, tokens):
        return {"role": "assistant", "content": "ok"}, SimpleNamespace(is_clean=True)


class _FakeService:
    training_session_id = "session-1"

    def __init__(self, trainer: _FakeTrainer, *, fail_delete: bool = False) -> None:
        self.trainer = trainer
        self.exit_events: list[str] = []
        self.fail_delete = fail_delete

    def create_lora_training_client(self, **kwargs):
        return self.trainer

    def create_sampling_client(self, model_path, tokenizer):
        reply = SimpleNamespace(sequences=[SimpleNamespace(tokens=[7])])
        return SimpleNamespace(sample=lambda **kwargs: _done(reply))

    def delete_training_session(self) -> None:
        self.exit_events.append("delete")
        if self.fail_delete:
            raise RuntimeError("internal cleanup details")

    def close(self) -> None:
        self.exit_events.append("close")


@pytest.mark.parametrize(
    ("no_promote", "promoted_model", "fail_delete", "exit_events"),
    [
        (True, None, False, ["close"]),
        (False, None, False, ["promote", "close"]),
        (False, "accounts/acme/models/muse-starter-sl-r1", False, ["promote", "delete", "close"]),
        (False, "accounts/acme/models/muse-starter-sl-r1", True, ["promote", "delete", "close"]),
    ],
)
def test_a_stopped_run_prints_a_command_that_resumes_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    no_promote: bool,
    promoted_model: str | None,
    fail_delete: bool,
    exit_events: list[str],
) -> None:
    rows = [{"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "ok"}]}
            for i in range(12)]
    monkeypatch.setattr(starter, "_prepare", lambda args: (tmp_path, rows[2:], rows[:2], None, _FakeRenderer(), {}))
    monkeypatch.setattr(starter, "_connect", lambda: (None, "acme"))
    monkeypatch.setattr(serverless, "enable_serverless_supervised_409_retry", lambda service: None)
    monkeypatch.setenv("FIREWORKS_API_KEY", "unused")
    third_run = "acme/run-" + "2" * 32
    runs = [_FakeTrainer(fail_on_call=3), _FakeTrainer(NEXT_RUN_REF, fail_on_call=1), _FakeTrainer(third_run)]
    services = [_FakeService(runs[0]), _FakeService(runs[1]), _FakeService(runs[2], fail_delete=fail_delete)]
    pending = iter(services)
    monkeypatch.setattr(sdk, "FiretitanServiceClient", lambda **kwargs: next(pending))

    def promote_tuned(service: _FakeService, _account: str, _run_id: str, _model: str, notify=None) -> str | None:
        service.exit_events.append("promote")
        return promoted_model

    monkeypatch.setattr(starter, "_promote_tuned", promote_tuned)

    def stopped_command(args):
        with pytest.raises(RuntimeError, match="trainer went away"):
            starter.cmd_launch_serverless(args)
        return capsys.readouterr().err.strip().splitlines()[-1]

    # The first run stops in step 3 and points at its step-2 checkpoint.
    first = stopped_command(_launch_args("--allow-paid"))
    assert f"--init-from-checkpoint {RUN_REF}/starter-step-2" in first
    # The resumed run saves that state again in its own session, so when it stops it points there.
    second = stopped_command(starter.parse_args(shlex.split(first)[3:]))
    assert f"--init-from-checkpoint {NEXT_RUN_REF}/starter-step-2" in second
    assert runs[1].events == ["sampler:starter-base", f"load:{RUN_REF}/starter-step-2", "save_state:starter-step-2"]

    args = starter.parse_args(shlex.split(second)[3:])
    args.no_promote = no_promote
    assert starter.cmd_launch_serverless(args) == 0
    # Each stopped run released its slot before the next one started.
    assert [service.exit_events for service in services] == [["delete", "close"], ["delete", "close"], exit_events]
    stderr = capsys.readouterr().err
    assert ("Could not release the training slot." in stderr) is fail_delete
    assert "internal cleanup details" not in stderr
    # The base snapshot comes from the fresh adapter, before the checkpoint loads.
    assert runs[2].events == [
        "sampler:starter-base",
        f"load:{NEXT_RUN_REF}/starter-step-2",
        "save_state:starter-step-2",
        "train",
        "train",
        "save_state:starter-step-4",
        "train",
        "sampler:starter-tuned",
    ]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (summary["steps"], summary["resumed_from"]) == (5, f"{NEXT_RUN_REF}/starter-step-2")
    # The sampleable paths are this attempt's sampler checkpoints, not a resume checkpoint.
    sampler_checkpoints = summary["sampler_checkpoints"]
    assert (sampler_checkpoints["base"], sampler_checkpoints["tuned"]) == (
        f"{third_run}/starter-base",
        f"{third_run}/starter-tuned",
    )
    assert f'create_sampling_client(model_path="{third_run}/starter-tuned")' in stderr
    assert "this attempt only" in summary["cost"]["evaluation_sampling"]["note"]

    with pytest.raises(SystemExit, match="past this run's 5 steps"):
        starter.cmd_launch_serverless(_launch_args("--init-from-checkpoint", f"{RUN_REF}/starter-step-6", "--allow-paid"))


def _patch_launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, service) -> None:
    rows = [{"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "ok"}]}
            for i in range(12)]
    monkeypatch.setattr(starter, "_prepare", lambda args: (tmp_path, rows[2:], rows[:2], None, _FakeRenderer(), {}))
    monkeypatch.setattr(starter, "_connect", lambda: (None, "acme"))
    monkeypatch.setattr(serverless, "enable_serverless_supervised_409_retry", lambda service: None)
    monkeypatch.setenv("FIREWORKS_API_KEY", "unused")
    monkeypatch.setattr(sdk, "FiretitanServiceClient", lambda **kwargs: service)


class _PeekingTrainer(_FakeTrainer):
    """Reads the run's files mid-run, the way an agent or the run page would."""

    def __init__(self, run_dir: Path) -> None:
        super().__init__()
        self.run_dir = run_dir
        self.seen: dict[str, str] = {}

    def forward_backward(self, batch, loss_fn):
        if len(self.batches) == 1:
            self.seen = {name: (self.run_dir / name).read_text() for name in ("metrics.jsonl", "progress.jsonl")}
        return super().forward_backward(batch, loss_fn)


def test_a_launch_reports_progress_to_the_terminal_the_event_log_and_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    trainer = _PeekingTrainer(tmp_path)
    _patch_launch(monkeypatch, tmp_path, _FakeService(trainer))

    def promote_tuned(service, account, run_id, model, notify=None):
        notify("promoting", model="accounts/acme/models/muse-starter-sl-r1")
        notify("promoted", model="accounts/acme/models/muse-starter-sl-r1")
        return "accounts/acme/models/muse-starter-sl-r1"

    monkeypatch.setattr(starter, "_promote_tuned", promote_tuned)
    assert starter.cmd_launch_serverless(_launch_args("--allow-paid")) == 0

    # Step 1's rows were on disk while step 2 was running.
    assert '"step": 1' in trainer.seen["metrics.jsonl"]
    assert '"event": "step_finished"' in trainer.seen["progress.jsonl"]
    events = [json.loads(line)["event"] for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert events[0] == "run_started" and events[-1] == "run_finished"
    assert events.count("step_finished") == 5 and events.count("evaluation_finished") == 2
    assert events.index("promoting") < events.index("promoted")
    finished = json.loads((tmp_path / "progress.jsonl").read_text().splitlines()[-1])
    # Without --no-promote the page shows the model; the adapter is there for runs that skip promotion.
    assert finished["model"] == "accounts/acme/models/muse-starter-sl-r1" and finished["sampler_checkpoint"]
    assert (tmp_path / "run.html").is_file()
    err = capsys.readouterr().err
    assert "Ctrl-C stops the run and prints how to continue it." in err
    assert "✓ Connected. Training session: session-1" in err
    assert "✓ Step 1/5 done in 0s · loss 0.5" in err
    assert err.index("Promoting the tuned adapter") < err.index("✓ Promoted: accounts/acme/models/muse-starter-sl-r1")
    # Each step checkpoint is labeled resume-only, and the summary ends by naming the
    # sampler checkpoint to sample instead.
    saved = f"✓ Saved a resumable checkpoint at step 2: {RUN_REF}/starter-step-2 (resume only; cannot be sampled)"
    assert saved in err
    lines = err.splitlines()
    sample = lines.index("  Sample the tuned adapter (works after the run ends, kept about 30 days):")
    assert lines[sample + 1] == f'    create_sampling_client(model_path="{RUN_REF}/starter-tuned")'
    assert lines[sample + 2].startswith(f"  Base adapter for comparison: {RUN_REF}/starter-base. The starter-step-N")
    assert lines[sample + 2].endswith("create_sampling_client cannot load them.")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["sampler_checkpoints"] == {
        "base": f"{RUN_REF}/starter-base",
        "tuned": f"{RUN_REF}/starter-tuned",
        "note": starter.SAMPLER_CHECKPOINTS_NOTE,
    }
    assert "create_sampling_client" in starter.SAMPLER_CHECKPOINTS_NOTE
    assert "starter-step-N checkpoints only resume training" in starter.SAMPLER_CHECKPOINTS_NOTE


def test_a_known_start_failure_prints_one_plain_line_before_the_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
    error = APIStatusError("SDK diagnostic", response=response, body={"error": {"message": "private upstream diagnostic"}})
    service = _FakeService(_FakeTrainer())
    service.create_lora_training_client = lambda **kwargs: (_ for _ in ()).throw(error)
    _patch_launch(monkeypatch, tmp_path, service)

    with pytest.raises(APIStatusError):
        starter.cmd_launch_serverless(_launch_args("--allow-paid"))
    err = capsys.readouterr().err
    assert "✗ Serverless training is at a run limit, usually your account's limit of concurrent runs." in err
    assert "Details: HTTP 429\n" in err
    assert "private upstream diagnostic" not in err
    rows = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert [row["event"] for row in rows[-2:]] == ["error", "stopped"]
    assert rows[-2]["kind"] == "run_limit"
    # A failed setup may already hold a run, so the starter releases the session anyway.
    assert service.exit_events == ["delete", "close"]


def test_ctrl_c_while_connecting_releases_the_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = _FakeService(_FakeTrainer())

    def interrupted(**kwargs):
        raise KeyboardInterrupt

    service.create_lora_training_client = interrupted
    _patch_launch(monkeypatch, tmp_path, service)
    with pytest.raises(KeyboardInterrupt):
        starter.cmd_launch_serverless(_launch_args("--allow-paid"))
    assert service.exit_events == ["delete", "close"]


class _InterruptedTrainer(_FakeTrainer):
    """Ctrl-C while the starter saves the base adapter, before training starts."""

    def save_weights_for_sampler(self, name):
        raise KeyboardInterrupt


def test_ctrl_c_during_setup_is_recorded_as_a_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_launch(monkeypatch, tmp_path, _FakeService(_InterruptedTrainer()))
    with pytest.raises(KeyboardInterrupt):
        starter.cmd_launch_serverless(_launch_args("--allow-paid"))
    rows = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "stopped" and rows[-1]["reason"] == "ctrl_c"
    assert "error" not in [row["event"] for row in rows]
    assert "The run stopped after step 0" in capsys.readouterr().err
