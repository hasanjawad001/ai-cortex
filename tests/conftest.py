import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from rich.console import Console

import ai_cortex.config as config
import ai_cortex.setup_wizard as setup_wizard


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    config_dir = tmp_path / ".ai-cortex"
    config_file = str(config_dir / "config.yaml")
    monkeypatch.setattr(config, "CONFIG_DIR", str(config_dir))
    monkeypatch.setattr(config, "CONFIG_FILE", config_file)
    monkeypatch.setattr(setup_wizard, "CONFIG_FILE", config_file)
    for var in ("AI_CORTEX_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    return config_file


@pytest.fixture
def quiet_console():
    return Console(file=io.StringIO(), width=120)


@pytest.fixture
def fake_server():
    servers = []

    def start(handler):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                code, payload, content_type = handler(self.command, self.path, self.headers, body)
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.end_headers()
                self.wfile.write(payload if isinstance(payload, bytes) else json.dumps(payload).encode())

            do_GET = do_POST = respond

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}"

    yield start
    for server in servers:
        server.shutdown()


def ollama_running() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen(os.environ.get("AI_CORTEX_TEST_OLLAMA", "http://localhost:11434") + "/api/tags", timeout=2)
        return True
    except Exception:
        return False
