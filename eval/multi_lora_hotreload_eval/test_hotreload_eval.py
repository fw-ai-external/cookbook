from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from hotreload_eval import EvalConfig, MultiLoraHotReloadEvaluator, _parse_args


@pytest.fixture
def evaluator(tmp_path):
    data_path = tmp_path / "eval.jsonl"
    data_path.write_text('{"prompt":"hello"}\n')
    instance = MultiLoraHotReloadEvaluator.__new__(MultiLoraHotReloadEvaluator)
    instance.cfg = EvalConfig(
        account_id="test",
        base_model="accounts/test/models/base",
        deployment_id="hotreload",
        deployment_shape="accounts/test/deploymentShapes/example/versions/v1",
        lora_models=["accounts/test/models/adapter"],
        eval_dataset_path=str(data_path),
        results_dir=str(tmp_path / "results"),
    )
    return instance


def test_create_deployment_uses_configured_shape_and_replica_bounds(evaluator):
    def create(body, *, deployment_id):
        assert deployment_id == "hotreload"
        assert body.pop("displayName").startswith("cookbook-eval-")
        assert body == {
            "baseModel": evaluator.cfg.base_model,
            "deploymentShape": evaluator.cfg.deployment_shape,
            "enableHotReloadLatestAddon": True,
            "enableHotLoad": True,
            "hotLoadBucketType": "FW_HOSTED",
            "minReplicaCount": 1,
            "maxReplicaCount": 1,
        }
        return {"name": "accounts/test/deployments/hotreload", "state": "CREATING"}

    evaluator.cp = SimpleNamespace(create_deployment=create)
    assert evaluator.create_hot_reload_deployment()["state"] == "CREATING"


COLLISION = "Deployment ID hotreload belongs to another deployment"
UNKNOWN = "Could not confirm whether hotreload was created"


def _status_error(method: str, status: int) -> httpx.HTTPStatusError:
    request = httpx.Request(method, "https://example.invalid/deployments/hotreload")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(f"{method} {status}", request=request, response=response)


@pytest.mark.parametrize("status", [None, 400, 401, 403, 404, 408, 409, 422, 500])
@pytest.mark.parametrize("lookup", ["foreign", "missing", "failed", "empty"])
def test_create_failure_never_deletes_unowned_deployment(
    evaluator: MultiLoraHotReloadEvaluator, caplog: pytest.LogCaptureFixture, status: int | None, lookup: str
) -> None:
    deleted = []
    create_error = httpx.ReadTimeout("create failed") if status is None else _status_error("POST", status)

    def create(*_args, **_kwargs):
        raise create_error

    def get_deployment(deployment_id: str) -> dict[str, Any]:
        if lookup == "missing":
            raise _status_error("GET", 404)
        if lookup == "failed":
            raise httpx.ReadTimeout("lookup failed")
        return {"displayName": "another-run"} if lookup == "foreign" else {}

    evaluator.cp = SimpleNamespace(
        create_deployment=create,
        get_deployment=get_deployment,
        delete_deployment=lambda deployment_id, **_kwargs: deleted.append(deployment_id),
    )
    with caplog.at_level("WARNING", logger="hotreload_eval"), pytest.raises(type(create_error)) as raised:
        evaluator.run()
    assert raised.value is create_error
    assert deleted == []
    expected = COLLISION if lookup == "foreign" else UNKNOWN
    rejected_and_missing = status in (400, 401, 403, 404, 409, 422) and lookup == "missing"
    assert [entry.getMessage().split(".")[0] for entry in caplog.records] == ([] if rejected_and_missing else [expected])


def test_empty_deployment_id_fails_before_api_call(evaluator):
    evaluator.cfg.deployment_id = ""
    with pytest.raises(ValueError, match="non-empty short deployment ID"):
        evaluator.run()


def test_readiness_failure_cleans_up_owned_deployment(evaluator):
    deleted = []
    evaluator.cp = SimpleNamespace(
        create_deployment=lambda *args, **kwargs: {"state": "CREATING"},
        delete_deployment=deleted.append,
    )

    def timeout(deployment_id):
        raise TimeoutError(deployment_id)

    evaluator.wait_for_deployment_ready = timeout
    with pytest.raises(TimeoutError, match="hotreload"):
        evaluator.run()
    assert deleted == ["hotreload"]

@pytest.mark.parametrize("cleanup_deployment", [True, False])
@pytest.mark.parametrize("post_error", [None, 400, 401, 409, 500])
def test_lost_create_response_recovers_and_cleans_up_owned_deployment(
    evaluator: MultiLoraHotReloadEvaluator, post_error: int | None, cleanup_deployment: bool,
) -> None:
    record: dict[str, Any] = {}
    deleted: list[str] = []
    evaluator.cfg.cleanup_deployment = cleanup_deployment

    def create(body: dict[str, Any], *, deployment_id: str) -> dict[str, Any]:
        record.update(body)  # The create committed; only its response is lost.
        raise httpx.ReadTimeout("response lost") if post_error is None else _status_error("POST", post_error)

    def timeout(deployment_id: str) -> None:
        raise TimeoutError(deployment_id)

    evaluator.cp = SimpleNamespace(
        create_deployment=create,
        get_deployment=lambda deployment_id: record,
        delete_deployment=deleted.append,
    )
    evaluator.wait_for_deployment_ready = timeout
    with pytest.raises(TimeoutError, match="hotreload"):
        evaluator.run()
    assert deleted == (["hotreload"] if cleanup_deployment else [])


@pytest.mark.parametrize(
    ("owner", "cleanup_deployment", "message", "expected_deleted"),
    [
        ("self", True, None, ["hotreload"]),
        ("self", False, None, []),
        ("another-run", True, COLLISION, []),
        (None, True, UNKNOWN, []),
    ],
    ids=["owned", "owned-no-cleanup", "foreign", "missing"],
)
def test_interrupted_create_cleans_up_only_an_owned_deployment(
    evaluator: MultiLoraHotReloadEvaluator,
    caplog: pytest.LogCaptureFixture,
    owner: str | None,
    cleanup_deployment: bool,
    message: str | None,
    expected_deleted: list[str],
) -> None:
    record: dict[str, Any] = {}
    deleted: list[str] = []
    interrupt = KeyboardInterrupt()
    evaluator.cfg.cleanup_deployment = cleanup_deployment

    def create(body: dict[str, Any], *, deployment_id: str) -> dict[str, Any]:
        if owner is not None:
            record.update(body)
        if owner == "another-run":
            record["displayName"] = owner
        raise interrupt

    def get_deployment(deployment_id: str) -> dict[str, Any]:
        if not record:
            raise _status_error("GET", 404)
        return record

    evaluator.cp = SimpleNamespace(
        create_deployment=create,
        get_deployment=get_deployment,
        delete_deployment=deleted.append,
    )
    with caplog.at_level("WARNING", logger="hotreload_eval"), pytest.raises(KeyboardInterrupt) as raised:
        evaluator.run()
    assert raised.value is interrupt
    assert deleted == expected_deleted
    assert [entry.getMessage().split(".")[0] for entry in caplog.records] == ([message] if message else [])

def test_interrupt_during_create_readback_rechecks_ownership(
    evaluator: MultiLoraHotReloadEvaluator,
) -> None:
    record: dict[str, Any] = {}
    deleted: list[str] = []
    reads = 0

    def create(body: dict[str, Any], *, deployment_id: str) -> dict[str, Any]:
        record.update(body)
        raise httpx.ReadTimeout("POST committed before response was lost")

    def lookup(deployment_id: str) -> dict[str, Any]:
        nonlocal reads
        reads += 1
        if reads == 1:
            raise KeyboardInterrupt
        return record

    evaluator.cp = SimpleNamespace(
        create_deployment=create, get_deployment=lookup, delete_deployment=deleted.append
    )
    with pytest.raises(KeyboardInterrupt):
        evaluator.run()
    assert reads == 2
    assert deleted == ["hotreload"]


@pytest.mark.parametrize("cleanup", [False, True])
def test_reuse_cli_deletes_only_with_explicit_cleanup(evaluator, monkeypatch, cleanup):
    args = [
        "eval", "--account-id", "test", "--base-model", evaluator.cfg.base_model,
        "--deployment-id", "hotreload", "--deployment-shape", evaluator.cfg.deployment_shape,
        "--lora-models", "", "--eval-dataset", evaluator.cfg.eval_dataset_path,
        "--results-dir", evaluator.cfg.results_dir, "--no-create-deployment",
    ]
    if cleanup:
        args.append("--cleanup")
    monkeypatch.setattr("sys.argv", args)
    evaluator.cfg = _parse_args()
    deleted = []
    evaluator.cp = SimpleNamespace(delete_deployment=deleted.append)
    evaluator.run()
    assert deleted == (["hotreload"] if cleanup else [])
