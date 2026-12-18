"""Answers the engine's MCP requests by running the agent's Python tools."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import secrets
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

from .errors import ToolError
from .tools import Tool

log = logging.getLogger("obey_voice")

SERVER_NAME = "agent"
PREFIX = SERVER_NAME + "__"
_LINE_LIMIT = 16 * 1024 * 1024


class ToolHost:
    """A loopback listener for the relay the engine starts."""

    def __init__(self, tools: Sequence[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}
        self._secret = secrets.token_hex(32)
        self._server: asyncio.Server | None = None
        self._connections: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0, limit=_LINE_LIMIT)

    def mcp_config(self) -> dict[str, Any]:
        """The mcp.json that makes the engine start the relay."""
        assert self._server is not None
        return {
            "mcpServers": {
                SERVER_NAME: {
                    "command": sys.executable,
                    "args": ["-I", str(Path(__file__).with_name("_relay.py"))],
                    "env": {
                        "OBEY_VOICE_SDK_PORT": str(self._server.sockets[0].getsockname()[1]),
                        "OBEY_VOICE_SDK_SECRET": self._secret,
                    },
                }
            }
        }

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
        for task in list(self._connections):
            task.cancel()
        await asyncio.gather(*self._connections, return_exceptions=True)

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._connections.add(task)
        calls: dict[Any, asyncio.Task[None]] = {}
        try:
            given = await reader.readline()
            if not hmac.compare_digest(given.strip(), self._secret.encode()):
                return
            while line := await reader.readline():
                message = json.loads(line)
                method, ident = message.get("method"), message.get("id")
                params = message.get("params") or {}
                if method == "tools/call":
                    call = asyncio.create_task(self._call(writer, ident, params))
                    calls[ident] = call
                    call.add_done_callback(partial(_forget, calls, ident))
                elif method == "notifications/cancelled":
                    if running := calls.get(params.get("requestId")):
                        running.cancel()
                elif ident is not None and method is not None:
                    _send(writer, ident, self._answer(method, params))
        except (OSError, ValueError, asyncio.CancelledError) as error:
            log.debug("tool relay closed: %r", error)
        finally:
            self._connections.discard(task)
            for call in list(calls.values()):
                call.cancel()
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    def _answer(self, method: str, params: dict[str, Any]) -> dict[str, Any] | None:
        if method == "initialize":
            return {
                "protocolVersion": params.get("protocolVersion"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "obey-voice-sdk", "version": "1"},
            }
        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": tool.parameters,
                    }
                    for tool in self._tools.values()
                ]
            }
        return {} if method == "ping" else None

    async def _call(self, writer: asyncio.StreamWriter, ident: Any, params: dict[str, Any]) -> None:
        name, failed = str(params.get("name")), True
        try:
            if name not in self._tools:
                raise ToolError(f"unknown tool {name!r}")
            text = await self._tools[name].call(params.get("arguments") or {})
            failed = False
        except ToolError as error:
            text = str(error)
        except Exception as error:
            log.error("tool %s failed", name, exc_info=error)
            text = "the tool failed"
        _send(writer, ident, {"content": [{"type": "text", "text": text}], "isError": failed})


def _send(writer: asyncio.StreamWriter, ident: Any, result: dict[str, Any] | None) -> None:
    reply: dict[str, Any] = {"jsonrpc": "2.0", "id": ident}
    if result is None:
        reply["error"] = {"code": -32601, "message": "method not found"}
    else:
        reply["result"] = result
    writer.write(json.dumps(reply, ensure_ascii=False).encode() + b"\n")


def _forget(calls: dict[Any, asyncio.Task[None]], ident: Any, _: asyncio.Task[None]) -> None:
    calls.pop(ident, None)
