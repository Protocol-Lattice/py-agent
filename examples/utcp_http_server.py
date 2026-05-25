from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import _bootstrap  # noqa: F401
from agents_as_utcp_tools import build_registry


HOST = "127.0.0.1"
PORT = 8765


def make_handler(base_url: str) -> type[BaseHTTPRequestHandler]:
    registry = build_registry(base_url)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if urlparse(self.path).path != "/utcp":
                self._write_json({"error": "not found"}, status=404)
                return
            self._write_json(registry.manual())

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if not path.startswith("/tools/"):
                self._write_json({"error": "not found"}, status=404)
                return
            tool_name = path.rsplit("/", 1)[-1]
            try:
                payload = self._read_json()
                response = registry.call(f"team.{tool_name}", payload)
            except Exception as exc:
                self._write_json({"error": str(exc)}, status=400)
                return
            self._write_json({"response": response})

        def log_message(self, format: str, *args: object) -> None:
            return

        def _read_json(self) -> dict[str, object]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("request body must be a JSON object")
            return payload

        def _write_json(self, payload: dict[str, object], status: int = 200) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def run(host: str = HOST, port: int = PORT) -> None:
    base_url = f"http://{host}:{port}"
    server = ThreadingHTTPServer((host, port), make_handler(base_url))
    print(f"Serving UTCP manual at {base_url}/utcp")
    print(f"POST agent calls to {base_url}/tools/researcher or {base_url}/tools/writer")
    server.serve_forever()


if __name__ == "__main__":
    run()
