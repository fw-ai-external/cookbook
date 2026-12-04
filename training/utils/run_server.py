"""Serve a run's page and event log on a local address while the script runs.

Many terminals, including some built into editors and agent apps, do not open
``file://`` links but do open ``http://`` ones. :class:`RunServer` serves
exactly two files from the run directory, ``run.html`` and ``progress.jsonl``,
on ``127.0.0.1`` at a free port, so the script can print links that work there.
Nothing else is served, and the server only accepts connections from this
machine. The files sit under a random path that only the printed links carry,
so other users of a shared machine can't read them by guessing the port. It
runs on a daemon thread and ends with the script.
"""

from __future__ import annotations

import secrets
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

__all__ = ["RunServer"]

_HOST = "127.0.0.1"
# Ask the browser for the current page or log every time.
_NO_STORE = "no-store"
# A page that has asked for an update this recently is treated as open.
_VIEWER_TIMEOUT_S = 15.0
_WAIT_POLL_S = 0.2
# How quickly stop() returns.
_SHUTDOWN_POLL_S = 0.1


class RunServer:
    """Serve ``<run_dir>/<page_file>`` and the log file under ``/<random>/``.

    ``start`` returns ``False`` when the port cannot be opened; callers then
    fall back to ``file://`` links.
    """

    def __init__(self, run_dir: Path, *, page_file: str, log_file: str) -> None:
        self.run_dir = run_dir
        self.page_file = page_file
        self.log_file = log_file
        self.page_version = 0
        self._secret = secrets.token_urlsafe(16)
        self._served_version = -1
        self._last_page_request: float | None = None
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def base_url(self) -> str | None:
        if self._httpd is None:
            return None
        return f"http://{_HOST}:{self._httpd.server_address[1]}/{self._secret}"

    def url(self, file_name: str) -> str | None:
        base = self.base_url
        return f"{base}/{file_name}" if base else None

    def start(self) -> bool:
        prefix = f"/{self._secret}/"
        hosts: set[str] = set()
        routes = {
            prefix: (self.page_file, "text/html; charset=utf-8"),
            prefix + self.page_file: (self.page_file, "text/html; charset=utf-8"),
            prefix + self.log_file: (self.log_file, "text/plain; charset=utf-8"),
        }
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 (http.server naming)
                # A Host other than this address means a page on another site reached it (DNS rebinding).
                route = routes.get(self.path.split("?", 1)[0]) if self.headers.get("Host") in hosts else None
                if route is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                name, content_type = route
                version = server.page_version
                try:
                    body = (server.run_dir / name).read_bytes()
                except OSError:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                if name == server.page_file:
                    server._page_served(version)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", _NO_STORE)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass  # Keep request lines out of the training output.

        try:
            httpd = ThreadingHTTPServer((_HOST, 0), Handler)
        except OSError:
            return False
        httpd.daemon_threads = True
        port = httpd.server_address[1]
        hosts.update({f"{_HOST}:{port}", f"localhost:{port}"})
        self._httpd = httpd
        self._thread = threading.Thread(target=httpd.serve_forever, args=(_SHUTDOWN_POLL_S,), name="run-page-server", daemon=True)
        self._thread.start()
        return True

    def _page_served(self, version: int) -> None:
        with self._lock:
            self._served_version = max(self._served_version, version)
            self._last_page_request = time.monotonic()

    def wait_for_viewers(self, timeout_s: float) -> None:
        """Give an open page up to ``timeout_s`` to fetch the latest version.

        Returns at once when no page has asked for an update recently, so a
        script with no browser watching exits without delay.
        """
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                last, served = self._last_page_request, self._served_version
            if last is None or time.monotonic() - last > _VIEWER_TIMEOUT_S or served >= self.page_version:
                return
            time.sleep(_WAIT_POLL_S)

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
