"""The two loopback services the engine calls back into."""

import asyncio
import json
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import AsyncIterator
from typing import Any

import pytest

from obey_voice import Agent, Message, ToolError
from obey_voice._modelhost import ModelHost
from obey_voice._toolhost import ToolHost
from obey_voice.tools import as_tool


def greet(name: str) -> str:
    """Greet someone."""
    if name == "nobody":
        raise ToolError("there is nobody to greet")
    if name == "crash":
        raise KeyError("internal detail")
    return f"hello {name}"


async def relay(host: ToolHost, *messages: dict[str, Any], secret: str | None = None) -> list[Any]:
    """Run the relay as the engine does."""
    server = host.mcp_config()["mcpServers"]["agent"]
    env = server["env"] | ({"OBEY_VOICE_SDK_SECRET": secret} if secret else {})
    process = await asyncio.create_subprocess_exec(
        server["command"], *server["args"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    assert process.stdin
    assert process.stdout
    replies = []
    for message in messages:
        process.stdin.write(json.dumps(message).encode() + b"\n")
        line = await process.stdout.readline()
        if not line:
            break
        replies.append(json.loads(line))
    process.stdin.close()
    await process.wait()
    return replies


def call(ident: int, tool: str, /, **arguments: Any) -> dict[str, Any]:
    params = {"name": tool, "arguments": arguments}
    return {"jsonrpc": "2.0", "id": ident, "method": "tools/call", "params": params}


def test_tools_run_here_through_the_relay() -> None:
    async def run() -> list[Any]:
        host = ToolHost([as_tool(greet)])
        await host.start()
        try:
            return await relay(
                host,
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                call(2, "greet", name="Ada"),
                call(3, "greet", name="nobody"),
                call(4, "greet", name="crash"),
                call(5, "run_command"),
                {"jsonrpc": "2.0", "id": 6, "method": "resources/list"},
            )
        finally:
            await host.close()

    listed, *answers, unsupported = asyncio.run(run())
    assert [tool["name"] for tool in listed["result"]["tools"]] == ["greet"]
    said = [(a["result"]["content"][0]["text"], a["result"]["isError"]) for a in answers]
    assert said == [
        ("hello Ada", False),
        ("there is nobody to greet", True),
        ("the tool failed", True),
        ("unknown tool 'run_command'", True),
    ]
    assert unsupported["error"]["code"] == -32601


def test_another_local_program_cannot_call_the_tools() -> None:
    async def run() -> list[Any]:
        host = ToolHost([as_tool(greet)])
        await host.start()
        try:
            return await relay(host, call(1, "greet", name="Ada"), secret="guess")
        finally:
            await host.close()

    assert asyncio.run(run()) == []


def post(url: str, body: dict[str, Any]) -> list[Any]:
    request = urllib.request.Request(url, json.dumps(body).encode())
    with urllib.request.urlopen(request) as response:
        return [json.loads(line) for line in response]


def test_respond_streams_the_conversation_back() -> None:
    heard: list[list[Message]] = []
    errors: list[Exception] = []

    async def respond(messages: list[Message]) -> AsyncIterator[str]:
        heard.append(messages)
        yield "one "
        if messages[-1].content == "fail":
            raise RuntimeError("no model")
        yield "two"

    async def run() -> None:
        host = ModelHost(respond, errors.append)
        await host.start()
        chat = host.url + "/api/chat"
        ask = {"messages": [{"role": "user", "content": "hi"}]}
        try:
            warmup = await asyncio.to_thread(post, chat, ask | {"options": {"num_predict": 1}})
            assert warmup[0]["done"]
            assert heard == []
            *pieces, done = await asyncio.to_thread(post, chat, ask)
            assert [piece["message"]["content"] for piece in pieces] == ["one ", "two"]
            assert done["done"]
            assert heard == [[Message("user", "hi")]]
            fail = {"messages": [{"role": "user", "content": "fail"}]}
            assert "error" in (await asyncio.to_thread(post, chat, fail))[-1]
            assert [str(error) for error in errors] == ["no model"]
            with pytest.raises(urllib.error.HTTPError, match="404"):
                await asyncio.to_thread(post, host.url[:-1] + "x/api/chat", ask)
        finally:
            await host.close()

    asyncio.run(run())


def test_agents_that_cannot_work_are_refused() -> None:
    async def respond(messages: list[Message]) -> str:
        return ""

    with pytest.raises(ValueError, match="either model or respond"):
        Agent("Ada", "Help.")
    with pytest.raises(ValueError, match="either model or respond"):
        Agent("Ada", "Help.", model="m", respond=respond)
    with pytest.raises(ValueError, match="call tools from it"):
        Agent("Ada", "Help.", respond=respond, tools=[greet])
    with pytest.raises(ValueError, match="same name"):
        Agent("Ada", "Help.", model="m", tools=[greet, greet])


def test_python_version_is_supported() -> None:
    assert sys.version_info >= (3, 11)
