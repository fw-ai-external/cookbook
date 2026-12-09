"""Tier configuration from cookbook recipes and CLI through the SDK (v1 & v2)."""

import json
from contextlib import ExitStack, closing
from importlib import import_module
from unittest.mock import MagicMock

import httpx
import pytest
from fireworks.training import sdk
from fireworks.training.sdk._wire import training_v2_pb2 as wire_pb, transport as wire_transport

from training.recipes import dpo_loop, sft_loop
from training.recipes.experiment import async_rl_loop_serverless as async_rl
from training.utils import serverless as serverless_utils

GLM_FLASH = "accounts/fireworks/models/glm-5p3-flash"
GATEWAY = "https://api.example.test"
TIER_HEADER = "Fireworks-Training-Tier"


def test_recipe_rejects_tier_without_serverless(monkeypatch, tmp_path):
    ds = tmp_path / "rows.jsonl"
    ds.write_text("{}\n")
    for recipe in (sft_loop, dpo_loop):
        monkeypatch.setattr(recipe, "setup_serverless_training", MagicMock(side_effect=AssertionError("no I/O")))
        with pytest.raises(ValueError, match="requires serverless=True"):
            recipe.main(recipe.Config(log_path=str(tmp_path / "logs"), base_model=GLM_FLASH, dataset=str(ds), training_tier="free"))


def test_serverless_recipes_send_tier_on_create_model(monkeypatch, tmp_path):
    """v1/v2 wire forwarding is covered by the SDK tests; this checks the cookbook hands the tier to the SDK."""
    monkeypatch.setenv("TINKER_TELEMETRY", "0")
    reqs, run_id = [], "run-abc:train:0"

    def proto(msg, **hdrs):
        return httpx.Response(200, content=msg.SerializeToString(), headers={"content-type": wire_transport.PROTOBUF_CONTENT_TYPE, **hdrs})

    def respond(req):
        reqs.append(req)
        return {
            "create_session": lambda: proto(wire_pb.CreateSessionResponse(session_id="ts-1234")),
            "create_model": lambda: proto(wire_pb.SubmitResponse(), **{wire_transport.REQUEST_ID_HEADER: "req-1"}),
            "retrieve_future": lambda: proto(wire_pb.FutureResponse(create_model=wire_pb.CreateModelResult(model_id=run_id)), **{wire_transport.FUTURE_STATE_HEADER: "done", wire_transport.FUTURE_OP_HEADER: "create_model", wire_transport.MODEL_ID_HEADER: run_id}),
        }[req.url.path.rsplit("/", 1)[-1]]()

    def connect(**kwargs):
        svc = sdk.FiretitanServiceClient(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)), _client_config={"use_pyqwest_transport": False})
        svc._cp_account_id = "acme"
        return svc

    monkeypatch.setattr(serverless_utils, "FiretitanServiceClient", connect)
    monkeypatch.setattr(async_rl, "FiretitanServiceClient", connect)
    monkeypatch.setattr(serverless_utils, "FireworksClient", MagicMock(return_value=MagicMock(account_id="acme")))
    monkeypatch.delenv("FIREWORKS_API_EXTRA_HEADERS", raising=False)
    monkeypatch.delenv("FIREWORKS_TRAINING_TIER", raising=False)
    for flow, tier in (("sft", "free"), ("rl", "paid")):
        reqs.clear()
        if flow == "sft":
            with ExitStack() as stack:
                serverless_utils.setup_serverless_training(sft_loop.Config(base_model=GLM_FLASH, lora_rank=8, max_seq_len=512, log_path=str(tmp_path), training_tier=tier), api_key="fw-test", base_url=GATEWAY, additional_headers={}, stack=stack)
        else:
            with closing(async_rl._make_service("fw-test", GATEWAY)) as svc:
                svc.create_lora_training_client(GLM_FLASH, **serverless_utils.training_tier_kwargs(tier))
        assert [(r.url.path.rsplit("/", 1)[-1], r.headers.get(TIER_HEADER)) for r in reqs] == [("create_session", None), ("create_model", tier), ("retrieve_future", None)]


def test_serverless_example_cli(monkeypatch, capsys):
    for mod_name, build in (("sft.train_sft_serverless", "build_config"), ("rl.deepmath.train_deepmath_serverless", "config_from_args")):
        mod = import_module(f"training.examples.{mod_name}")
        assert getattr(mod, build)(mod.parse_args(["--training-tier", "free"])).training_tier == "free"
    mod = import_module("training.examples.sft.train_sft_serverless")
    monkeypatch.setattr(mod.sft_loop, "main", lambda _cfg, **_kw: (_ for _ in ()).throw(sdk.FreeTierError("active free run", status_code=400, reason="FREE_TIER_CONCURRENCY_LIMIT")))
    with pytest.raises(SystemExit) as exited:
        mod.main(["--training-tier", "free", "--base-model", GLM_FLASH])
    assert exited.value.code == 3 and "active free run" in capsys.readouterr().err



def _write_progress(run_dir, events):
    (run_dir / "progress.jsonl").write_text(
        "\n".join(e if isinstance(e, str) else json.dumps(e) for e in events) + "\n"
    )


def test_sft_serverless_note_names_this_runs_open_session(tmp_path):
    from training.examples.sft import train_sft_serverless as sft_example

    _write_progress(
        tmp_path,
        [
            {"event": "run_started"},
            {"event": "session_started", "session": "accounts/acme/trainingSessions/ts-old"},
            {"event": "run_started"},  # a resumed run appends to the same file
            "not json",
            {"event": "session_started", "session": "accounts/acme/trainingSessions/ts-new"},
            {"event": "run_finished"},
        ],
    )

    note = sft_example.open_session_note(str(tmp_path))

    assert "accounts/acme/trainingSessions/ts-new is still open" in note
    assert "ts-old" not in note
    assert (
        "python -m training.examples.sft.train_sft_serverless --delete-session accounts/acme/trainingSessions/ts-new"
        in note
    )


@pytest.mark.parametrize(
    "base_url",
    [None, "https://api.fireworks.ai/", "https://api.fireworks.ai/training/v1/serverless"],
)
def test_sft_serverless_delete_session_uses_the_gateway_root(monkeypatch, capsys, base_url):
    from training.examples.sft import train_sft_serverless as sft_example

    calls = []

    class FakeClient:
        def __init__(self, *, api_key, base_url):
            calls.append(("init", api_key, base_url))

        def delete_training_session(self, name):
            calls.append(("delete", name))

        def close(self):
            calls.append(("close",))

    monkeypatch.setenv("FIREWORKS_API_KEY", "test-key")
    if base_url is None:
        monkeypatch.delenv("FIREWORKS_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("FIREWORKS_BASE_URL", base_url)
    monkeypatch.setattr(sft_example.sdk, "FireworksClient", FakeClient)
    monkeypatch.setattr(
        sft_example.progress_utils, "run_with_progress", lambda *a, **k: pytest.fail("must not train")
    )

    result = sft_example.main(["--delete-session", "accounts/acme/trainingSessions/ts-1"])

    assert result == {"deleted_session": "accounts/acme/trainingSessions/ts-1"}
    assert calls == [
        ("init", "test-key", "https://api.fireworks.ai"),
        ("delete", "accounts/acme/trainingSessions/ts-1"),
        ("close",),
    ]
    assert "Deleted training session accounts/acme/trainingSessions/ts-1." in capsys.readouterr().out


def test_sft_serverless_delete_session_needs_a_key(monkeypatch):
    from training.examples.sft import train_sft_serverless as sft_example

    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="FIREWORKS_API_KEY is not set"):
        sft_example.delete_session("accounts/acme/trainingSessions/ts-1")


def test_sft_serverless_note_skips_runs_without_their_own_session(tmp_path):
    from training.examples.sft import train_sft_serverless as sft_example

    assert sft_example.open_session_note(str(tmp_path)) == ""
    # The previous run's session is not this run's: a refused resume opens none.
    _write_progress(
        tmp_path,
        [
            {"event": "run_started"},
            {"event": "session_started", "session": "accounts/acme/trainingSessions/ts-old"},
            {"event": "run_started"},
        ],
    )
    assert sft_example.open_session_note(str(tmp_path)) == ""
    _write_progress(tmp_path, [{"event": "run_started"}, {"event": "session_started", "session": "ts-bare"}])
    assert "serverless#step-3-clean-up" in sft_example.open_session_note(str(tmp_path))


@pytest.mark.parametrize("fails", [False, True])
def test_sft_serverless_main_prints_the_note_after_success_and_failure(tmp_path, monkeypatch, capsys, fails):
    from training.examples.sft import train_sft_serverless as sft_example

    def fake_run(_main, _config, *, run_dir, **_kwargs):
        _write_progress(
            tmp_path,
            [{"event": "run_started"}, {"event": "session_started", "session": "accounts/acme/trainingSessions/ts-1"}],
        )
        if fails:
            raise RuntimeError("step failed")
        return {"steps": 1}

    monkeypatch.setattr(sft_example.progress_utils, "run_with_progress", fake_run)
    args = ["--base-model", GLM_FLASH, "--log-path", str(tmp_path)]
    if fails:
        with pytest.raises(RuntimeError):
            sft_example.main(args)
    else:
        assert sft_example.main(args) == {"steps": 1}
    assert "accounts/acme/trainingSessions/ts-1 is still open" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name",
    ["", "accounts/acme/models/my-model", "accounts/acme/trainingSessions/ts-1/extra", "ts-1"],
)
def test_sft_serverless_delete_session_rejects_other_names(monkeypatch, name):
    from training.examples.sft import train_sft_serverless as sft_example

    monkeypatch.setenv("FIREWORKS_API_KEY", "test-key")
    monkeypatch.setattr(sft_example.sdk, "FireworksClient", lambda **_: pytest.fail("must not call the API"))
    monkeypatch.setattr(
        sft_example.progress_utils, "run_with_progress", lambda *a, **k: pytest.fail("must not train")
    )
    with pytest.raises(SystemExit, match="needs a training session name"):
        sft_example.main(["--delete-session", name])


def test_run_summary_reports_wall_time_and_tier(monkeypatch):
    monkeypatch.setattr(serverless_utils.time, "monotonic", lambda: 3725.0)
    service = MagicMock(default_training_tier=sdk.TrainingTier.FREE)
    summary = serverless_utils.run_summary

    assert summary(started_at=0.0, service=service, training_tier=None) == "wall time 1:02:05, tier free"
    assert summary(started_at=3700.0, service=service, training_tier="paid") == "wall time 0:00:25, tier paid"
    assert summary(started_at=3725.0, service=MagicMock(default_training_tier=None), training_tier=None).endswith("tier paid")
    assert summary(started_at=0.0, service=None, training_tier=None, serverless=False).endswith("tier dedicated")
