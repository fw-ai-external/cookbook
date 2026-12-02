"""Configure Harbor's E2B HTTP transport."""

from __future__ import annotations

import logging
import os
from functools import cache
from importlib.metadata import PackageNotFoundError, version

from training.utils.errors import UserConfigError

logger = logging.getLogger(__name__)

ENVIRONMENT_IMPORT_PATH = (
    "training.examples.harbor_rl.sandboxes.e2b.isolated:IsolatedTitoE2BEnvironment"
)


@cache
def require_e2b_versions() -> None:
    message = "Isolated E2B TITO requires Harbor 0.21.0 and E2B 2.62.0"
    try:
        supported = version("harbor") == "0.21.0" and version("e2b") == "2.62.0"
    except PackageNotFoundError:
        raise UserConfigError(message) from None
    if not supported:
        raise UserConfigError(message)


def configure_http_transport() -> str:
    http_version = os.environ.get("E2B_HTTP_VERSION") or "1.1"
    if http_version not in {"1.1", "2"}:
        raise UserConfigError("E2B_HTTP_VERSION must be '1.1' or '2'")
    require_e2b_versions()
    from e2b.connection_config import resolve_http_version

    os.environ["E2B_HTTP_VERSION"] = http_version
    if resolve_http_version() != http_version:
        raise UserConfigError("Installed e2b SDK did not honor E2B_HTTP_VERSION")
    logger.info("Harbor E2B HTTP transport version=%s", http_version)
    return http_version
