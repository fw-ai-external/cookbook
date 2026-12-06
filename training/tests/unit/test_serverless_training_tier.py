"""Tier configuration from cookbook recipes and CLI through the SDK (v1 & v2)."""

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
