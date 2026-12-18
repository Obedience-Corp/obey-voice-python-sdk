"""Define a voice agent."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ._modelhost import Respond
from .session import Session
from .sync import SyncSession
from .tools import Tool, as_tool


class Agent:
    """A voice agent: who it is, what it can do and which model answers.

    Give ``model`` for a model your Ollama server has, or ``respond`` for a
    function of your own that answers. One agent can have many sessions.

    :param name: what the agent is called. The model sees it.
    :param instructions: who the agent is and how it should behave.
    :param model: an Ollama model. It must support tool calls if you give tools.
    :param respond: called with the conversation for each turn. An async
        generator is spoken as it goes; an async function is spoken when it returns.
    :param tools: functions the model may call, with ``model``.
    :param voice: a voice of ``speech_engine``; see ``obey-voice voices``.
    :param speech_engine: an Obey Voice ``tts_provider``.
    :param ollama_host: the Ollama server, by default ``OLLAMA_HOST`` or this machine.
    :param tool_timeout: seconds one tool call may take, from 1 to 120.
    :param settings: other Obey Voice settings; see its configuration guide.
    :param engine: the obey-voice program, by default the one on ``PATH``.
    :param models_dir: where the speech models are, by default the shared folder.
    """

    def __init__(
        self,
        name: str,
        instructions: str,
        *,
        model: str | None = None,
        respond: Respond | None = None,
        tools: Sequence[Callable[..., Any] | Tool] = (),
        voice: str | None = None,
        speech_engine: str = "kokoro",
        ollama_host: str | None = None,
        tool_timeout: int = 30,
        settings: Mapping[str, Any] | None = None,
        engine: str | os.PathLike[str] | None = None,
        models_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if not name.strip() or not instructions.strip():
            raise ValueError("an agent needs a name and instructions")
        if (model is None) == (respond is None):
            raise ValueError("give an agent either model or respond")
        if respond is not None and (tools or ollama_host):
            raise ValueError("respond runs your own model: call tools from it, without tools=")
        if not 1 <= tool_timeout <= 120:
            raise ValueError("tool_timeout must be from 1 to 120 seconds")
        self.name = name
        self.instructions = instructions
        self.model = model
        self.respond = respond
        self.tools = tuple(as_tool(function) for function in tools)
        if len({tool.name for tool in self.tools}) != len(self.tools):
            raise ValueError("two tools have the same name")
        self.voice = voice
        self.speech_engine = speech_engine
        self.ollama_host = ollama_host
        self.tool_timeout = tool_timeout
        self.settings = dict(settings or {})
        self.engine = engine
        self.models_dir = os.fspath(models_dir) if models_dir is not None else None

    def __repr__(self) -> str:
        return f"Agent(name={self.name!r}, tools={[tool.name for tool in self.tools]})"

    def session(self) -> Session:
        """A new conversation, to use with ``async with``."""
        return Session(self)

    def sync_session(self) -> SyncSession:
        """A new conversation for code without asyncio, to use with ``with``."""
        return SyncSession(self)
