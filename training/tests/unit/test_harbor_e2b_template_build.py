"""Verify that the isolated E2B template only loads pinned images."""

from __future__ import annotations

import hashlib
from unittest.mock import MagicMock

import pytest

from training.examples.harbor_rl.sandboxes.e2b.template_build import (
    BASE_IMAGE,
    COMPOSE_VERSION,
    ENGINE_VERSION,
    docker_template,
)

e2b = pytest.importorskip("e2b")


def test_docker_template_checks_pins_and_starts_one_local_daemon(monkeypatch, tmp_path):
    data = b"image archive fixture"
    digest = hashlib.sha256(data).hexdigest()
    archive = tmp_path / f"images-{digest}.tar.gz"
    archive.write_bytes(data)
    tito = "sha256:" + "1" * 64
    task = "sha256:" + "2" * 64
    builder = MagicMock()
    template = MagicMock()
    template.return_value.from_image.return_value = builder
    for method in ("run_cmd", "copy", "set_user"):
        getattr(builder, method).return_value = builder
    monkeypatch.setattr(e2b, "Template", template)

    assert (
        docker_template(archive, [tito, task], archive_sha256=digest)
        is builder.set_start_cmd.return_value
    )
    template.assert_called_once_with(file_context_path=tmp_path)
    template.return_value.from_image.assert_called_once_with(BASE_IMAGE)
    builder.copy.assert_called_once_with(
        archive.name, "/tmp/harbor-tito-images.tar", user="root", mode=0o600
    )
    packages, load = (call.args[0] for call in builder.run_cmd.call_args_list)
    assert f"docker-ce=5:{ENGINE_VERSION}-1" in packages
    assert f"docker-compose-plugin={COMPOSE_VERSION}-1" in packages
    assert f"{digest}  /tmp/harbor-tito-images.tar" in load
    assert load.index("sha256sum -c -") < load.index("load --input")
    start, ready = builder.set_start_cmd.call_args.args
    assert "--host=unix:///var/run/docker.sock" in start
    assert "tcp://" not in start
    assert "docker info" in ready and tito in ready and task in ready


def test_docker_template_rejects_unpinned_archive_or_image(tmp_path):
    archive = tmp_path / "task.tar.gz"
    archive.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="content-addressed"):
        docker_template(archive, [], archive_sha256="a" * 64)
    pinned = tmp_path / f"images-{'a' * 64}.tar.gz"
    archive.rename(pinned)
    with pytest.raises(ValueError, match="immutable Docker image"):
        docker_template(pinned, ["image:latest"], archive_sha256="a" * 64)
