"""Verify that E2B preparation binds reusable, content-pinned templates."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from training.examples.harbor_rl.sandboxes.e2b import templates


def test_reuse_ready_template_before_packing_images(monkeypatch):
    sdk = pytest.importorskip("e2b")
    entries = [
        SimpleNamespace(tag="build-failed", build_id="unverified", created_at=3),
        SimpleNamespace(tag="isolated-v2-second", build_id="new", created_at=2),
        SimpleNamespace(tag="isolated-v2-first", build_id="old", created_at=1),
    ]
    monkeypatch.setattr(sdk.AsyncTemplate, "exists", AsyncMock(return_value=True))
    monkeypatch.setattr(sdk.AsyncTemplate, "get_tags", AsyncMock(return_value=entries))
    builder = AsyncMock()

    assert asyncio.run(templates._get_or_build("agent", builder, {}, 30)) == (
        "agent:isolated-v2-first",
        "old",
        True,
    )
    builder.assert_not_awaited()


def test_prebuild_pins_one_build_and_writes_v3_manifest(monkeypatch, tmp_path):
    pytest.importorskip("harbor")
    sdk = pytest.importorskip("e2b")
    task = tmp_path / "task"
    (task / "environment").mkdir(parents=True)
    (task / "task.toml").write_text(
        'version = "1.0"\n[environment]\ncpus = 2\nmemory_mb = 2560\nstorage_mb = 0\n'
        f'docker_image = "sha256:{"a" * 64}"\n'
    )
    rows = [{"task_name": task.name, "path": str(task)}]
    monkeypatch.setattr(templates, "task_config_from_row", lambda row: row)
    images = {
        name: ("harbor-tito-image:" + digit * 64, "sha256:" + digit * 64)
        for name, digit in (("main", "a"), ("tito", "b"))
    }
    monkeypatch.setattr(templates, "_prepared_images", lambda *_: images)
    monkeypatch.setattr(
        templates,
        "_archive_images",
        lambda _images, directory: (directory / "image", "digest"),
    )
    recipe = object()
    monkeypatch.setattr(
        templates.template_build, "docker_template", lambda *_, **__: recipe
    )
    monkeypatch.setattr(sdk.AsyncTemplate, "exists", AsyncMock(return_value=False))
    built = {}

    async def build(template, *, name, **resources):
        assert template is recipe
        assert resources == {"cpu_count": 2, "memory_mb": 2560, "min_free_disk_mb": 0}
        alias, tag = name.split(":")
        assert tag.startswith("build-")
        built[alias] = [SimpleNamespace(tag=tag, build_id="ready")]
        return SimpleNamespace(build_id="ready")

    async def publish(source, tag):
        alias, staging = source.split(":")
        assert built[alias][0].tag == staging
        built[alias].append(SimpleNamespace(tag=tag, build_id="ready"))
        return SimpleNamespace(tags=[tag], build_id="ready")

    async def remove(alias, staging):
        assert built[alias][0].tag == staging
        built[alias].pop(0)

    async def tags(alias):
        return built[alias]

    monkeypatch.setattr(sdk.AsyncTemplate, "build", build)
    monkeypatch.setattr(sdk.AsyncTemplate, "assign_tags", publish)
    monkeypatch.setattr(sdk.AsyncTemplate, "remove_tags", remove)
    monkeypatch.setattr(sdk.AsyncTemplate, "get_tags", tags)
    records = asyncio.run(templates.prebuild_e2b_templates(rows, trials_dir=tmp_path))
    templates.bind_e2b_templates(rows, records)

    assert templates.prepared_e2b_template(rows[0]) == records[0]
    record = records[0]
    assert record.build_id == "ready"
    assert not record.existed
    assert record.images == images
    document = json.loads((tmp_path / "e2b-templates.json").read_text())
    assert document["format_version"] == 3
    assert document["templates"][0]["template_name"] == record.template_name
    assert templates.load_e2b_manifest(tmp_path / "e2b-templates.json") == {
        record.task_name: record
    }

    rows[0]["_harbor_isolated_e2b"]["images"]["main"] = ("invalid", "sha256:invalid")
    with pytest.raises(ValueError, match="Malformed E2B template image pins"):
        templates.prepared_e2b_template(rows[0])

    asyncio.run(templates.verify_e2b_template(record))
    templates.verify_e2b_task(record, task)
    (task / "tests").mkdir()
    (task / "tests" / "test.sh").write_text("exit 1")
    with pytest.raises(ValueError, match="changed after preparation"):
        templates.verify_e2b_task(record, task)
    built[record.template_name.split(":")[0]][0].build_id = "changed"
    with pytest.raises(ValueError, match="missing or changed"):
        asyncio.run(templates.verify_e2b_template(record))


def test_preparation_requires_prebuilt_task_images(monkeypatch):
    calls = []

    def docker(*args):
        calls.append(args)
        if args[1] == "inspect":
            return f"{args[-1]} linux/amd64"
        assert args[1] == "tag"
        return ""

    monkeypatch.setattr(templates, "_docker", docker)
    monkeypatch.setattr(templates, "prepare_docker_tito_image", lambda: "sha256:" + "b" * 64)
    with pytest.raises(ValueError, match="requires a prebuilt image"):
        templates._prepared_images(None, {})
    with pytest.raises(ValueError, match="requires a prebuilt image"):
        templates._prepared_images("sha256:" + "a" * 64, {"peer": {"build": "."}})
    with pytest.raises(ValueError, match="requires a prebuilt image"):
        templates._prepared_images("sha256:" + "a" * 64, {"peer": {"image": "example:latest"}})
    assert not calls

    images = templates._prepared_images("sha256:" + "a" * 64, {})
    assert set(images) == {"main", "tito"}
    assert all(args[0] == "image" for args in calls)


def test_prepared_image_manifest_requires_content_pins(tmp_path):
    path = tmp_path / "images.json"
    image_id = "sha256:" + "a" * 64
    path.write_text(json.dumps({"fixture": image_id}))
    assert templates.load_prepared_task_images(path) == {"fixture": image_id}
    path.write_text(json.dumps({"fixture": "example:latest"}))
    with pytest.raises(ValueError, match="immutable Docker images"):
        templates.load_prepared_task_images(path)


def test_prepared_record_rejects_task_mismatch():
    record = templates.E2BTemplateRecord(
        "first", "agent:isolated-v2-tag", True, "build", {}, "a" * 64
    )
    with pytest.raises(ValueError, match="different task"):
        templates.bind_e2b_templates([{"task_name": "second"}], [record])
