"""An Ollama stand-in that answers from a script, so tests need no model."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class ScriptedOllama:
    """Calls ``call`` on a new question when tools are offered, then says ``answer``."""

    def __init__(self) -> None:
        self.call: tuple[str, dict[str, Any]] | None = None
        self.answer = "Here is the answer."
        self.chats: list[dict[str, Any]] = []
        self.hold = threading.Event()
        self.hold.set()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_HEAD(self) -> None:
                self.send_response(200)
                self.end_headers()

            def do_GET(self) -> None:
                self._send({"version": "0.40.0", "models": [{"name": "m", "model": "m"}]})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                if self.path == "/api/show":
                    info = {"general.architecture": "x", "x.context_length": 32768}
                    self._send({"capabilities": ["completion", "tools"], "model_info": info})
                else:
                    self._send(*outer._chat(body))

            def _send(self, *values: dict[str, Any]) -> None:
                self.send_response(200)
                self.end_headers()
                for value in values:
                    self.wfile.write(json.dumps(value).encode() + b"\n")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _chat(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        done = {"model": "m", "done": True, "done_reason": "stop", "message": {"role": "assistant"}}
        messages = body.get("messages") or []
        if not messages or (body.get("options") or {}).get("num_predict") == 1:
            return [done]
        self.chats.append(body)
        self.hold.wait(30)
        message: dict[str, Any] = {"role": "assistant", "content": self.answer}
        if self.call and body.get("tools") and messages[-1]["role"] == "user":
            name, arguments = self.call
            function = {"name": name, "arguments": arguments}
            message = {"role": "assistant", "content": "", "tool_calls": [{"function": function}]}
        return [{"model": "m", "done": False, "message": message}, done]
