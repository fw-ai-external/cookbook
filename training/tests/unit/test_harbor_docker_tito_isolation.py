from __future__ import annotations

import json

import pytest

from training.examples.harbor_rl.sandboxes.docker import tito


def test_stage_mounts_private_state_only_into_trusted_service(tmp_path):
    bundle = tmp_path / "bundle.zip"
    bundle.touch()
    image = "sha256:fixture"
    with tito.stage_docker_tito(bundle, image) as stage:
        document = json.loads(stage.overlay.read_text())
        services = document["services"]
        assert services["main"] == {
            "networks": ["default"],
            "cap_drop": ["NET_RAW"],
            "dns": ["192.0.2.1"],
            "pull_policy": "never",
        }
        assert document["networks"]["default"] == {
            "driver": "bridge",
            "internal": True,
            "enable_ipv6": False,
            "driver_opts": {"com.docker.network.bridge.gateway_mode_ipv4": "isolated"},
        }
        sidecar = services["tito"]
        assert sidecar["image"] == image
        assert sidecar["networks"] == ["default", "tito-egress"]
        assert sidecar["cap_drop"] == ["ALL"]
        assert sidecar["read_only"]
        assert "ports" not in sidecar
        assert all(mount["read_only"] for mount in sidecar["volumes"][:3])
        assert (stage.root.stat().st_mode & 0o777) == 0o700
        assert not (stage.root / "input" / "spec.json").exists()
    assert not stage.root.exists()


@pytest.mark.asyncio
async def test_failed_topology_never_receives_launch_spec(monkeypatch, tmp_path):
    async def blocked(*_args):
        raise RuntimeError("Unexpected Docker networks")

    monkeypatch.setattr(tito.DockerTitoStage, "_verified_address", blocked)
    with tito.stage_docker_tito(tmp_path / "bundle.zip", "sha256:fixture") as stage:
        stage.bind_launch_spec(json.dumps({"trajectory_id": "fixture"}))
        with pytest.raises(RuntimeError, match="Unexpected Docker networks"):
            await stage.open(object(), timeout=1)
        assert not (stage.root / "input" / "spec.json").exists()
        assert not (stage.root / "input" / "address").exists()


@pytest.mark.asyncio
async def test_missing_trajectory_id_never_publishes_launch_spec(tmp_path):
    with tito.stage_docker_tito(tmp_path / "bundle.zip", "sha256:fixture") as stage:
        stage.bind_launch_spec("{}")
        with pytest.raises(ValueError, match="requires a trajectory ID"):
            await stage.open(object())
        assert not (stage.root / "input" / "spec.json").exists()


@pytest.mark.asyncio
async def test_startup_timeout_unlinks_launch_spec(monkeypatch, tmp_path):
    async def verified(*_args):
        return "192.0.2.2"

    monkeypatch.setattr(tito.DockerTitoStage, "_verified_address", verified)
    with tito.stage_docker_tito(tmp_path / "bundle.zip", "sha256:fixture") as stage:
        stage.bind_launch_spec(json.dumps({"trajectory_id": "fixture"}))
        with pytest.raises(TimeoutError):
            await stage.open(object(), timeout=0)
        assert not (stage.root / "input" / "spec.json").exists()


@pytest.mark.parametrize(
    ("document", "overrides", "match"),
    [
        ({"steps": [{"name": "next"}]}, {}, "single-step"),
        ({"verifier": {"environment_mode": "separate"}}, {}, "offline verifier"),
        ({"agent": {"allowed_hosts": ["example.invalid"]}}, {}, "offline agent"),
        ({}, {"environment": {"mounts": ["/fixture"]}}, "runtime overrides"),
        ({"environment": {"mounts": ["/fixture"]}}, {}, "runtime overrides"),
        (
            {
                "verifier": {
                    "network_mode": "no-network",
                    "environment": {
                        "docker_image": "example:verifier",
                        "mounts": ["/fixture"],
                    },
                }
            },
            {},
            "runtime overrides",
        ),
    ],
)
def test_docker_isolation_rejects_task_overrides(document, overrides, match):
    with pytest.raises(ValueError, match=match):
        tito.validate_docker_tito_task(
            document, overrides, prebuilt_image="example:fixture", has_dockerfile=False
        )


@pytest.mark.asyncio
async def test_service_failure_releases_private_launch_file(monkeypatch, tmp_path):
    async def verified(*_args):
        return "192.0.2.2"

    monkeypatch.setattr(tito.DockerTitoStage, "_verified_address", verified)
    with tito.stage_docker_tito(tmp_path / "bundle.zip", "sha256:fixture") as stage:
        (stage.artifacts / "FAILED").write_text("failed\n")
        stage.bind_launch_spec(json.dumps({"trajectory_id": "fixture"}))
        with pytest.raises(RuntimeError, match="exited before completing"):
            await stage.open(object(), timeout=1)
        assert not (stage.root / "input" / "spec.json").exists()


def test_isolated_launch_spec_never_enters_harbor_config(tmp_path):
    pytest.importorskip("harbor")
    from training.examples.harbor_rl.tito import trial

    harbor = trial._require_harbor()
    with tito.stage_docker_tito(tmp_path / "bundle.zip", "sha256:fixture") as stage:
        config = trial._build_trial_config(
            harbor,
            template=None,
            task_config={"path": str(tmp_path)},
            run_id="fixture",
            trials_dir=tmp_path,
            harbor_environment="docker",
            agent_import_path="example:FixtureAgent",
            agent_version="fixture",
            docker_stage=stage,
        )
        assert config.environment.extra_allowed_hosts == []
        assert not any(key.startswith("sidecar_") for key in config.agent.kwargs)
        assert not config.agent.extra_allowed_hosts
        assert not config.environment.extra_allowed_hosts
        assert config.environment.extra_docker_compose == [stage.overlay]
        assert config.artifacts == []


def test_upstream_credential_in_trusted_logs_rejects_trial(tmp_path):
    from training.examples.harbor_rl.tito import trial
    from training.utils.rl.async_rl.errors import RecoverableRolloutError

    fake_key = "synthetic-isolation-canary"
    with tito.stage_docker_tito(tmp_path / "bundle.zip", "sha256:fixture") as stage:
        (stage.artifacts / "sidecar.stderr").write_text(fake_key)
        with pytest.raises(RecoverableRolloutError) as caught:
            trial._retain_isolated_trial_evidence(stage, tmp_path, fake_key)
        assert caught.value.reason == "credential_exposure"
        retained = tmp_path / "artifacts" / "tito" / "logs" / "sidecar.stderr"
        assert fake_key not in retained.read_text()


@pytest.mark.asyncio
async def test_symlink_cannot_be_used_as_ready_endpoint(monkeypatch, tmp_path):
    async def verified(*_args):
        return "192.0.2.2"

    monkeypatch.setattr(tito.DockerTitoStage, "_verified_address", verified)
    with tito.stage_docker_tito(tmp_path / "bundle.zip", "sha256:fixture") as stage:
        (stage.artifacts / "endpoint.json").symlink_to(tmp_path / "host-only")
        stage.bind_launch_spec(json.dumps({"trajectory_id": "fixture"}))
        with pytest.raises(RuntimeError, match="invalid runtime file"):
            await stage.open(object(), timeout=1)
        assert not (stage.root / "input" / "spec.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "violation",
    [
        None,
        "extra_private_peer",
        "extra_egress_peer",
        "sidecar_image",
        "ip_forward",
        "task_egress",
        "task_mount",
        "relative_task_mount",
        "noncanonical_task_mount",
        "task_port",
        "task_extra_hosts",
        "wrong_companion_namespace",
        "peer_egress",
        "peer_mount",
        "duplicate_service",
    ],
)
async def test_runtime_attests_the_built_docker_boundary(
    monkeypatch, tmp_path, violation
):
    main_id, tito_id, companion_id, peer_id = (char * 64 for char in "abcd")
    private, egress = "fixture_default", "fixture_tito-egress"
    image = "sha256:fixture"

    def service(name, container_id, networks):
        return {
            "id": container_id,
            "image": image,
            "labels": {
                "com.docker.compose.service": name,
                "com.docker.compose.project": "fixture",
            },
            "host": {"Privileged": False, "PortBindings": {}},
            "mounts": [],
            "networks": {network: {"IPAddress": "192.0.2.2"} for network in networks},
        }

    task = service("main", main_id, [private])
    task["host"].update(Dns=["192.0.2.1"], CapDrop=["CAP_NET_RAW"])
    companion = service("companion", companion_id, [])
    companion["host"].update(
        NetworkMode=f"container:{main_id}", CapDrop=["CAP_NET_RAW"]
    )
    peer = service("peer", peer_id, [private])
    peer["host"].update(Dns=["192.0.2.1"], CapDrop=["NET_RAW"])
    sidecar = service("tito", tito_id, [private, egress])
    sidecar["host"].update(
        ReadonlyRootfs=True,
        CapDrop=["ALL"],
        SecurityOpt=["no-new-privileges:true"],
        Sysctls={"net.ipv4.ip_forward": "0"},
    )
    private_bridge = {
        "Name": private,
        "Internal": True,
        "EnableIPv6": False,
        "Options": {"com.docker.network.bridge.gateway_mode_ipv4": "isolated"},
        "Containers": {main_id: {}, tito_id: {}, peer_id: {}},
    }
    egress_bridge = {"Name": egress, "Containers": {tito_id: {}}}

    async def inspect(*args):
        if args[0] == "inspect":
            return "\n".join(
                json.dumps(item) for item in (task, sidecar, companion, peer)
            ).encode()
        return json.dumps([private_bridge, egress_bridge]).encode()

    monkeypatch.setattr(tito, "_docker_output", inspect)
    with tito.stage_docker_tito(
        tmp_path / "bundle.zip",
        image,
        task_services={"companion": {"network_mode": "service:main"}, "peer": {}},
    ) as stage:
        if violation == "extra_private_peer":
            private_bridge["Containers"]["extra"] = {}
        elif violation == "extra_egress_peer":
            egress_bridge["Containers"]["extra"] = {}
        elif violation == "sidecar_image":
            sidecar["image"] = "sha256:other"
        elif violation == "ip_forward":
            sidecar["host"]["Sysctls"]["net.ipv4.ip_forward"] = "1"
        elif violation == "task_egress":
            task["networks"][egress] = {}
        elif violation == "task_mount":
            task["mounts"].append({"Source": str(stage.root)})
        elif violation == "relative_task_mount":
            task["mounts"].append({"Source": "relative"})
        elif violation == "noncanonical_task_mount":
            # The shared attestor also receives pure VM paths that cannot be
            # resolved on the controller filesystem.
            task["mounts"].append(
                {"Source": f"{stage.root.parent}/fixture/../{stage.root.name}"}
            )
            with pytest.raises(RuntimeError, match="unsafe bind mount"):
                tito.attest_tito_project(
                    {
                        s["labels"]["com.docker.compose.service"]: s
                        for s in (task, sidecar, companion, peer)
                    },
                    [private_bridge, egress_bridge],
                    root=stage.root,
                    image=image,
                    task_services={
                        "companion": {"network_mode": "service:main"},
                        "peer": {},
                    },
                )
        elif violation == "task_port":
            task["host"]["PortBindings"] = {"18790/tcp": [{}]}
        elif violation == "task_extra_hosts":
            task["host"]["ExtraHosts"] = ["extra:192.0.2.1"]
        elif violation == "wrong_companion_namespace":
            companion["host"]["NetworkMode"] = "container:other"
        elif violation == "peer_egress":
            peer["networks"][egress] = {}
        elif violation == "peer_mount":
            peer["mounts"].append({"Source": "/fixture"})
        elif violation == "duplicate_service":
            peer["labels"]["com.docker.compose.service"] = "companion"
        containers = [main_id, tito_id, companion_id, peer_id]
        if violation is None:
            assert await stage._verified_container_address(containers) == "192.0.2.2"
        else:
            with pytest.raises(RuntimeError, match="Docker"):
                await stage._verified_container_address(containers)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "adapter_name",
        "agent_name",
        "run_method",
        "credential_file",
        "context_error_name",
    ),
    [
        ("pi", "ConfigurablePi", "_run_pi", "models.json", "NonZeroAgentExitCodeError"),
        (
            "opencode",
            "ConfigurableOpenCode",
            "_run_opencode",
            "opencode.json",
            "NonZeroAgentExitCodeError",
        ),
        (
            "mimoagent",
            "ConfigurableMimoAgent",
            "_run_driver",
            None,
            "NonZeroAgentExitCodeError",
        ),
        ("mini_swe", "ConfigurableMiniSweAgent", None, None, "RuntimeError"),
    ],
)
@pytest.mark.parametrize("overflow", [False, True])
async def test_isolated_runtime_seals_each_harness(
    monkeypatch,
    tmp_path,
    adapter_name,
    agent_name,
    run_method,
    credential_file,
    context_error_name,
    overflow,
):
    from importlib import import_module
    from types import SimpleNamespace

    pytest.importorskip("harbor")
    from harbor.models.agent.context import AgentContext

    from training.examples.harbor_rl.tito import harness

    module = import_module(
        f"training.examples.harbor_rl.harnesses.{adapter_name}.agent"
    )
    agent = getattr(module, agent_name)(
        logs_dir=tmp_path,
        context_limit=512,
        output_limit=32,
        tool_timeout_seconds=60,
    )
    calls = []

    class Environment:
        async def exec(self, *, command):
            assert credential_file and command.endswith(credential_file)
            calls.append("remove")
            return SimpleNamespace(return_code=0)

    class Runtime:
        async def open(self, environment):
            return {"openai_base_url": "http://policy.invalid/v1", "api_key": "fixture"}

        async def context_exhausted(self, environment):
            return overflow

        async def terminalize(self, environment, *, status, reason):
            calls.append((status, reason))

    async def run(*args):
        assert agent._policy_api_key == "fixture"
        calls.append("run")

    async def quiesce(*args, **kwargs):
        calls.append("quiesce")

    if run_method is None:
        monkeypatch.setattr(module.MiniSweAgent, "run", run)
    else:
        monkeypatch.setattr(agent, run_method, run)
    monkeypatch.setattr(harness, "quiesce_harness_process", quiesce)
    environment = Environment()
    agent._bind_policy_runtime(Runtime())
    await agent._open_tito(environment)
    if overflow:
        with pytest.raises(Exception, match="context_budget_exhausted") as caught:
            await agent.run("fixture", environment, AgentContext())
        assert type(caught.value).__name__ == context_error_name
        expected = ["run", "quiesce", ("failed", "context_budget_exhausted")]
    else:
        await agent.run("fixture", environment, AgentContext())
        expected = ["run", ("completed", None)]
    assert calls == expected + (["remove"] if credential_file else [])
    assert not agent._policy_api_key


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_before_cancel", [False, True])
async def test_harness_owns_terminal_seal_through_repeated_cancellation(
    monkeypatch,
    tmp_path,
    failure_before_cancel,
):
    import asyncio

    pytest.importorskip("harbor")
    from training.examples.harbor_rl.harnesses.pi.agent import ConfigurablePi
    from training.examples.harbor_rl.tito import harness

    agent = ConfigurablePi(
        logs_dir=tmp_path,
        context_limit=512,
        output_limit=32,
        tool_timeout_seconds=60,
    )
    running, sealing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    intents = []

    class Runtime:
        async def context_exhausted(self, environment):
            return False

        async def terminalize(self, environment, *, status, reason):
            intents.append((status, reason))
            sealing.set()
            await release.wait()
            raise OSError("detail stays out of error notes")

    async def run():
        running.set()
        if failure_before_cancel:
            raise ValueError("primary error")
        await asyncio.Future()

    async def quiesce(*args, **kwargs):
        pass

    monkeypatch.setattr(harness, "quiesce_harness_process", quiesce)
    agent._bind_policy_runtime(Runtime())
    task = asyncio.create_task(
        agent._run_with_tito(object(), run(), process_pattern="fixture")
    )
    await running.wait()
    if not failure_before_cancel:
        task.cancel()
    await sealing.wait()
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError) as caught:
        await task
    if failure_before_cancel:
        assert intents == [("failed", "ValueError")]
        assert isinstance(caught.value.__context__, ValueError)
        assert (
            "Harness failed before cancellation: ValueError" in caught.value.__notes__
        )
    else:
        assert intents == [("abandoned", "agent_cancelled")]
    assert "TITO cleanup failed: OSError" in caught.value.__notes__


@pytest.mark.parametrize("verifier_policy", ["no-network", "public", "allowlist"])
def test_pristine_verifier_requires_an_offline_policy(tmp_path, verifier_policy):
    document = {
        "verifier": {
            "environment_mode": "separate",
            "network_mode": verifier_policy,
            "environment": {"docker_image": "example:verifier"},
        }
    }
    kwargs = {"prebuilt_image": "example:agent", "has_dockerfile": False}
    if verifier_policy != "no-network":
        with pytest.raises(ValueError, match="offline verifier"):
            tito.validate_docker_tito_task(document, {}, **kwargs)
        return

    separate = tito.validate_docker_tito_task(document, {}, **kwargs)
    with tito.stage_docker_tito(
        tmp_path / "bundle.zip",
        "sha256:fixture",
        separate_verifier=separate,
    ) as stage:
        assert json.loads(stage.verifier_overlay.read_text()) == {
            "services": {"main": {"network_mode": "none", "cap_drop": ["NET_RAW"]}}
        }
        assert stage.root.name not in stage.verifier_overlay.read_text()


def test_e2b_can_pin_an_offline_dockerfile_only_verifier():
    document = {
        "verifier": {
            "environment_mode": "separate",
            "network_mode": "no-network",
        }
    }
    kwargs = {"prebuilt_image": "example:agent", "has_dockerfile": False}
    with pytest.raises(ValueError, match="offline verifier"):
        tito.validate_docker_tito_task(document, {}, **kwargs)
    assert tito.validate_docker_tito_task(
        document, {}, has_prepared_verifier=True, **kwargs
    )
    document["verifier"]["network_mode"] = "public"
    with pytest.raises(ValueError, match="offline verifier"):
        tito.validate_docker_tito_task(document, {}, has_prepared_verifier=True, **kwargs)


@pytest.mark.asyncio
async def test_rootless_sidecar_uses_runner_mapped_user(tmp_path, monkeypatch):
    pytest.importorskip("harbor")
    from training.examples.harbor_rl.sandboxes.docker.isolated import (
        DockerEnvironment,
        IsolatedTitoDockerEnvironment,
    )

    with tito.stage_docker_tito(tmp_path / "bundle.zip", "sha256:fixture") as stage:
        environment = object.__new__(IsolatedTitoDockerEnvironment)
        environment._is_pristine_verifier = False
        environment._tito_overlay = stage.overlay

        async def is_rootless(_):
            return True

        async def start(_, force_build):
            assert not force_build
            service = json.loads(stage.overlay.read_text())["services"]["tito"]
            assert service["user"] == "0:0"
            assert service["cap_drop"] == ["ALL"]

        monkeypatch.setattr(DockerEnvironment, "_is_rootless_docker", is_rootless)
        monkeypatch.setattr(DockerEnvironment, "start", start)
        await environment.start(False)


@pytest.mark.asyncio
@pytest.mark.parametrize("installed_version", ["2.4.6", "2.4.5"])
async def test_isolated_mini_swe_checks_baked_version_before_opening(
    tmp_path, installed_version
):
    from types import SimpleNamespace

    pytest.importorskip("harbor")
    from training.examples.harbor_rl.harnesses.mini_swe.agent import (
        ConfigurableMiniSweAgent,
    )

    agent = ConfigurableMiniSweAgent(
        logs_dir=tmp_path,
        context_limit=512,
        output_limit=32,
        tool_timeout_seconds=60,
    )
    calls = []

    class Environment:
        async def exec(self, *, command):
            assert "importlib.metadata" in command
            calls.append("check")
            return SimpleNamespace(return_code=0, stdout=installed_version)

    class Runtime:
        async def open(self, environment):
            calls.append("open")
            return {"openai_base_url": "http://policy.invalid/v1", "api_key": "fixture"}

    agent._bind_policy_runtime(Runtime())
    if installed_version == "2.4.6":
        await agent.install(Environment())
        assert agent.model_connection.env["LITELLM_LOCAL_MODEL_COST_MAP"] == "true"
        assert calls == ["check", "open"]
    else:
        with pytest.raises(RuntimeError, match="required in the prepared task image"):
            await agent.install(Environment())
        assert calls == ["check"]


def test_docker_isolation_freezes_only_supported_task_services(tmp_path):
    from training.examples.harbor_rl.sandboxes.docker.compose_policy import (
        read_isolated_task_services,
    )

    (tmp_path / "Dockerfile").write_text("FROM fixture:base\n")
    (tmp_path / "docker-compose.yaml").write_text(
        """services:
  companion:
    build:
      context: .
    network_mode: service:main
    command: ["sh", "-c", "echo $$FIXTURE"]
  peer:
    image: fixture:peer
    environment:
      FIXTURE: literal
"""
    )
    services = read_isolated_task_services(tmp_path)
    assert services["companion"] == {
        "build": {"context": str(tmp_path), "network": "none", "pull": False},
        "pull_policy": "build",
        "network_mode": "service:main",
        "command": ["sh", "-c", "echo $$FIXTURE"],
        "cap_drop": ["NET_RAW"],
        "restart": "no",
    }
    assert services["peer"]["networks"] == ["default"]
    assert services["peer"]["dns"] == ["192.0.2.1"]
    assert services["peer"]["environment"] == {"FIXTURE": "literal"}
    with tito.stage_docker_tito(
        tmp_path / "bundle.zip", "sha256:fixture", task_services=services
    ) as stage:
        frozen = json.loads(stage.overlay.read_text())
        assert frozen["services"]["companion"] == services["companion"]
        assert frozen["services"]["peer"] == services["peer"]


@pytest.mark.parametrize(
    "field",
    [
        {"ports": ["10080:80"]},
        {"networks": ["other"]},
        {"network_mode": "host"},
        {"network_mode": "service:tito"},
        {"env_file": "local.env"},
        {"environment": ["FIXTURE=literal"]},
        {"build": {"context": "."}},
        {"image": None},
        {"environment": {"FIXTURE": None}},
        {"environment": {"FIXTURE": "${OWNER_FIXTURE}"}},
        {"command": ["echo", "${OWNER_FIXTURE}"]},
        {"depends_on": ["tito"]},
        {"volumes": ["test-volume:/fixture"]},
    ],
)
def test_docker_isolation_rejects_out_of_scope_compose_service(tmp_path, field):
    from training.examples.harbor_rl.sandboxes.docker.compose_policy import (
        read_isolated_task_services,
    )

    (tmp_path / "docker-compose.yaml").write_text(
        json.dumps({"services": {"peer": {"image": "fixture:peer", **field}}})
    )
    with pytest.raises(ValueError, match="Isolated|isolated"):
        read_isolated_task_services(tmp_path)


def test_docker_isolation_compose_excludes_original_task_file_and_env(
    tmp_path, monkeypatch
):
    pytest.importorskip("harbor")
    from harbor.environments.docker.docker import DockerEnvironment

    from training.examples.harbor_rl.sandboxes.docker.isolated import (
        IsolatedTitoDockerEnvironment,
    )

    environment_dir = tmp_path / "task"
    sources = [
        environment_dir / file for file in ("docker-compose.yaml", "docker-compose.yml")
    ]
    overlay = tmp_path / "compose.json"
    monkeypatch.setenv("OWNER_FIXTURE", "synthetic")
    monkeypatch.setenv("COMPOSE_ENV_FILES", "/fixture")
    monkeypatch.setattr(
        DockerEnvironment,
        "_docker_compose_paths",
        property(lambda self: [*sources, overlay]),
    )
    environment = object.__new__(IsolatedTitoDockerEnvironment)
    environment.environment_dir = environment_dir
    monkeypatch.setattr(
        environment, "_compose_infra_env_vars", lambda: {"CONTEXT_DIR": str(tmp_path)}
    )

    assert environment._docker_compose_paths == [overlay]
    env = environment._compose_env_vars()
    assert "OWNER_FIXTURE" not in env
    assert "COMPOSE_ENV_FILES" not in env
    assert env["COMPOSE_DISABLE_ENV_FILE"] == "1"
    assert env["CONTEXT_DIR"] == str(tmp_path)


@pytest.mark.parametrize(
    ("task", "template"),
    [
        ({"environment": {"env": {"FIXTURE": "${OWNER_FIXTURE}"}}}, {}),
        ({}, {"agent": {"env": {"FIXTURE": "${OWNER_FIXTURE}"}}}),
        (
            {
                "verifier": {
                    "network_mode": "no-network",
                    "environment": {
                        "docker_image": "fixture:verifier",
                        "env": {"FIXTURE": "${OWNER_FIXTURE}"},
                    },
                }
            },
            {},
        ),
    ],
)
def test_docker_isolation_rejects_ambient_harbor_environment(task, template):
    with pytest.raises(ValueError, match="literal environment"):
        tito.validate_docker_tito_task(
            task, template, prebuilt_image="fixture:task", has_dockerfile=False
        )


@pytest.mark.parametrize("as_symlink", [False, True])
def test_docker_isolation_rejects_task_dotenv(tmp_path, as_symlink):
    from training.examples.harbor_rl.sandboxes.docker.compose_policy import (
        read_isolated_task_services,
    )

    dotenv = tmp_path / ".env"
    if as_symlink:
        dotenv.symlink_to(tmp_path / "absent")
    else:
        dotenv.write_text("FIXTURE=literal\n")
    with pytest.raises(ValueError, match="dotenv"):
        read_isolated_task_services(tmp_path)


def test_docker_isolation_rejects_build_and_compose_sources_outside_task(tmp_path):
    from training.examples.harbor_rl.sandboxes.docker.compose_policy import (
        has_local_dockerfile,
        read_isolated_task_services,
    )

    task = tmp_path / "task"
    task.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("marker")
    (task / "Dockerfile").symlink_to(outside)
    (task / "docker-compose.yaml").symlink_to(outside)
    with pytest.raises(ValueError, match="Dockerfile inside the task"):
        has_local_dockerfile(task)
    with pytest.raises(ValueError, match="task Compose file"):
        read_isolated_task_services(task)


@pytest.mark.parametrize(
    "document",
    [
        {"services": {"main": {"image": "fixture"}}},
        {"services": {"tito": {"image": "fixture"}}},
        {"services": {"peer": {"image": "fixture"}}, "networks": {"other": {}}},
        {"services": {"peer": {"build": {"context": "../outside"}}}},
        {"services": {"peer": {"build": {"context": ".", "args": {"A": "value"}}}}},
    ],
)
def test_docker_isolation_rejects_unsupported_task_topology(tmp_path, document):
    from training.examples.harbor_rl.sandboxes.docker.compose_policy import (
        read_isolated_task_services,
    )

    (tmp_path / "docker-compose.yaml").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="Isolated|isolated"):
        read_isolated_task_services(tmp_path)


@pytest.mark.parametrize(
    ("document", "template"),
    [
        ({"artifacts": [{"source": "/fixture", "service": "tito"}]}, {}),
        ({}, {"artifacts": [{"source": "/fixture", "service": "tito"}]}),
        ({"verifier": {"collect": [{"command": "true", "service": "tito"}]}}, {}),
    ],
)
def test_task_collection_cannot_access_trusted_tito_service(document, template):
    with pytest.raises(ValueError, match="cannot address the trusted TITO service"):
        tito.validate_docker_tito_task(
            document, template, prebuilt_image="fixture:task", has_dockerfile=False
        )
