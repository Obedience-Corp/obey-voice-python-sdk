"""Serves the agent's own respond function at an Ollama-shaped loopback address."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import secrets
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

log = logging.getLogger("obey_voice")

MODEL_NAME = "python-agent"
_MAX_BODY = 64 * 1024 * 1024


@dataclass(frozen=True)
class Message:
    """One message of the conversation, as a respond function receives it."""

    role: Literal["system", "user", "assistant"]
    content: str


Respond = Callable[[list[Message]], AsyncIterable[str] | Awaitable[str]]


class ModelHost:
    def __init__(self, respond: Respond, on_error: Callable[[Exception], None]) -> None:
        self._respond = respond
        self._on_error = on_error
        self._path = "/" + secrets.token_hex(32)
        self._server: asyncio.Server | None = None
        self._connections: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0)

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}{self._path}"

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
        try:
            await self._serve(reader, writer)
            await writer.drain()
        except (OSError, ValueError, EOFError, asyncio.CancelledError) as error:
            log.debug("model request closed: %r", error)
        finally:
            self._connections.discard(task)
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
        method, target, _ = head[0].split(" ", 2)
        headers = {
            key.strip().lower(): value.strip()
            for key, _, value in (line.partition(":") for line in head[1:] if line)
        }
        length = int(headers.get("content-length") or 0)
        if "chunked" in headers.get("transfer-encoding", "").lower():
            _reply(writer, 411, {"error": "a content length is required"})
            return
        if length > _MAX_BODY:
            _reply(writer, 413, {"error": "request too large"})
            return
        body = await reader.readexactly(length)
        prefix, path = target[: len(self._path)], target[len(self._path) :].partition("?")[0]
        if not secrets.compare_digest(prefix, self._path):
            _reply(writer, 404, {"error": "not found"})
        elif path == "/api/chat" and method == "POST":
            await self._chat(json.loads(body), reader, writer)
        elif path == "/api/show":
            _reply(
                writer,
                200,
                {
                    "capabilities": ["completion"],
                    "details": {"family": "python"},
                    "model_info": {
                        "general.architecture": "python",
                        "python.context_length": 1 << 20,
                    },
                },
            )
        elif path == "/api/tags":
            model = {"name": MODEL_NAME, "model": MODEL_NAME, "size": 1, "digest": "0" * 64}
            _reply(writer, 200, {"models": [model]})
        elif path == "/api/version":
            _reply(writer, 200, {"version": "0.40.0"})
        elif path in ("", "/"):
            _reply(writer, 200, {}, head_only=method == "HEAD")
        else:
            _reply(writer, 404, {"error": "not found"})

    async def _chat(
        self, request: dict[str, Any], reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        done = {
            "model": MODEL_NAME,
            "done": True,
            "done_reason": "stop",
            "message": {"role": "assistant", "content": ""},
        }
        messages = [
            Message(message["role"], message.get("content") or "")
            for message in request.get("messages") or []
            if message.get("role") in ("system", "user", "assistant")
        ]
        # The engine loads a model by asking for one token; that is not a turn.
        if not messages or (request.get("options") or {}).get("num_predict") == 1:
            _reply(writer, 200, done)
            return
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n"
        )
        produce = asyncio.create_task(self._produce(messages, writer, done))
        # The engine hangs up when the user interrupts.
        hangup = asyncio.create_task(reader.read(1))
        try:
            await asyncio.wait({produce, hangup}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (produce, hangup):
                task.cancel()
            await asyncio.gather(produce, hangup, return_exceptions=True)

    async def _produce(
        self, messages: list[Message], writer: asyncio.StreamWriter, done: dict[str, Any]
    ) -> None:
        try:
            pieces = _pieces(self._respond(messages))
            try:
                async for text in pieces:
                    if text:
                        message = {"role": "assistant", "content": text}
                        _line(writer, {"model": MODEL_NAME, "done": False, "message": message})
                        await writer.drain()
            finally:
                await pieces.aclose()
            _line(writer, done)
        except OSError:
            raise
        except Exception as error:
            log.error("respond failed", exc_info=error)
            self._on_error(error)
            _line(writer, {"error": "the agent's respond function failed"})


async def _pieces(answer: AsyncIterable[str] | Awaitable[str]) -> Any:
    if isinstance(answer, AsyncIterable):
        try:
            async for text in answer:
                yield text
        finally:
            if isinstance(answer, AsyncIterator) and inspect.isasyncgen(answer):
                await answer.aclose()
    else:
        yield await answer


def _line(writer: asyncio.StreamWriter, value: dict[str, Any]) -> None:
    writer.write(json.dumps(value, ensure_ascii=False).encode() + b"\n")


def _reply(
    writer: asyncio.StreamWriter, status: int, value: dict[str, Any], *, head_only: bool = False
) -> None:
    body = json.dumps(value).encode()
    writer.write(
        f"HTTP/1.1 {status} -\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
    )
    if not head_only:
        writer.write(body)
