"""Standalone stdlib program sent to the sandbox. No provider credentials."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

LIMIT = 8 * 1024 * 1024
lock = threading.Lock()


def emit(event, payload):
    with lock:
        print(json.dumps([event, payload]), flush=True)


class Chat(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        if self.path != "/v1/chat/completions" or not 0 < size <= LIMIT:
            self.send_error(400)
            return
        request = json.loads(self.rfile.read(size))
        emit("chat", request)
        body = sys.stdin.buffer.readline()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    config = json.loads(sys.stdin.buffer.readline())
    with HTTPServer(("127.0.0.1", 0), Chat) as server:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        os.environ.update(
            OPENAI_API_BASE=url, OPENAI_BASE_URL=url, OPENAI_API_KEY="sandbox"
        )
        if config["mini_swe"]:
            path = Path.home() / ".config/mini-swe-agent/.env"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f"OPENAI_API_BASE={url}\nOPENAI_BASE_URL={url}\n"
                "OPENAI_API_KEY=sandbox\nMSWEA_CONFIGURED=true\n"
                "MSWEA_GLOBAL_MODEL=openai/policy\nMSWEA_COST_TRACKING=ignore_errors\n"
            )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with subprocess.Popen(
            config["argv"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as child:
            while chunk := child.stdout.read1(16384):
                emit("output", chunk.decode(errors="replace"))
            code = child.wait()
        server.shutdown()
    for name in config["artifacts"]:
        path = Path(name)
        if path.is_file():
            with path.open("rb") as source:
                data = source.read(LIMIT + 1)
            if len(data) > LIMIT:
                raise ValueError("artifact exceeds size limit")
            emit("artifact", [name, data.decode()])
    emit("exit", code)


if __name__ == "__main__":
    main()
