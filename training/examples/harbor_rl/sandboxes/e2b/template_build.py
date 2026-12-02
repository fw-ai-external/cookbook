"""Build an E2B template with the isolated Docker runtime and offline images."""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from e2b.template.main import TemplateFinal

# This is E2B's published Linux amd64 base image. It includes the tools
# needed by envd and the template builder.
BASE_IMAGE = "e2bdev/base@sha256:352b792449ccf85bd46b4668cb8110c74044139ab5a9e5ea27df1716e228de43"
ENGINE_VERSION = "29.10.1"
COMPOSE_VERSION = "5.8.1"
CONTAINERD_VERSION = "2.4.2-4"
_DOCKER_APT_KEY_SHA256 = (
    "1500c1f56fa9e26b9b8f42452a553675796ade0807cdce11975eb98170b3a570"
)

_INSTALL_PACKAGES = f"""
set -eu
export DEBIAN_FRONTEND=noninteractive
. /etc/os-release
install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc
printf '%s\\n' "{_DOCKER_APT_KEY_SHA256}  /etc/apt/keyrings/docker.asc" | sha256sum -c -
chmod 0644 /etc/apt/keyrings/docker.asc
printf '%s\\n' "deb [arch=amd64 signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian $VERSION_CODENAME stable" >/etc/apt/sources.list.d/docker.list
apt-get update -qq
apt-get install -qy --no-install-recommends \\
    "docker-ce=5:{ENGINE_VERSION}-1~debian.$VERSION_ID~$VERSION_CODENAME" \\
    "docker-ce-cli=5:{ENGINE_VERSION}-1~debian.$VERSION_ID~$VERSION_CODENAME" \\
    "containerd.io={CONTAINERD_VERSION}~debian.$VERSION_ID~$VERSION_CODENAME" \\
    "docker-compose-plugin={COMPOSE_VERSION}-1~debian.$VERSION_ID~$VERSION_CODENAME"
systemctl --root=/ disable docker.service docker.socket containerd.service
rm -rf /var/lib/apt/lists/*
"""
_ARCHIVE_PATH = "/tmp/harbor-tito-images.tar"
_DAEMON = "dockerd --group=root --ip6tables=false"
_BUILD_SOCKET = "unix:///run/harbor-tito-template.sock"
_BUILD_DOCKER = f"docker --host={_BUILD_SOCKET}"
_LOAD_IMAGES = f"""
set -eu
{_DAEMON} --host={_BUILD_SOCKET} --pidfile=/run/harbor-tito-template.pid \\
    --exec-root=/run/harbor-tito-template --iptables=false --bridge=none \\
    >/tmp/harbor-tito-dockerd.log 2>&1 &
daemon=$!
trap 'kill "$daemon" 2>/dev/null || :; wait "$daemon" || :; rm -f /tmp/harbor-tito-dockerd.log' EXIT
for attempt in $(seq 50); do
    {_BUILD_DOCKER} info >/dev/null 2>&1 && break
    kill -0 "$daemon" || {{ tail -20 /tmp/harbor-tito-dockerd.log; exit 1; }}
    sleep .2
done
{_BUILD_DOCKER} info >/dev/null 2>&1 || {{ tail -20 /tmp/harbor-tito-dockerd.log; exit 1; }}
"""
_SHA256 = re.compile(r"[0-9a-f]{64}")
_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")


def docker_template(
    archive: Path, image_ids: Iterable[str], *, archive_sha256: str
) -> TemplateFinal:
    """Preload the verified archive from its dedicated build directory."""
    from e2b import Template

    if (
        not _SHA256.fullmatch(archive_sha256)
        or archive.name != f"images-{archive_sha256}.tar.gz"
        or archive.is_symlink()
        or not archive.is_file()
    ):
        raise ValueError(
            "E2B template requires a content-addressed Docker image archive"
        )
    images = sorted(set(image_ids))
    if not images or any(not _IMAGE_ID.fullmatch(image) for image in images):
        raise ValueError("E2B template requires immutable Docker image IDs")
    inspect_images = shlex.join(["image", "inspect", *images])
    load_images = (
        f"{_LOAD_IMAGES}"
        f"printf '%s\\n' '{archive_sha256}  {_ARCHIVE_PATH}' | sha256sum -c -\n"
        f"{_BUILD_DOCKER} load --input {_ARCHIVE_PATH}\n"
        f"{_BUILD_DOCKER} {inspect_images} >/dev/null\n"
        f"rm -f {_ARCHIVE_PATH}"
    )
    return (
        Template(file_context_path=archive.parent)
        .from_image(BASE_IMAGE)
        .run_cmd(_INSTALL_PACKAGES, user="root")
        .copy(archive.name, _ARCHIVE_PATH, user="root", mode=0o600)
        .run_cmd(load_images, user="root")
        .set_user("root")
        .set_start_cmd(
            f"exec {_DAEMON} --host=unix:///var/run/docker.sock --userland-proxy=false",
            f"docker info >/dev/null 2>&1 && docker {inspect_images} >/dev/null 2>&1",
        )
    )
