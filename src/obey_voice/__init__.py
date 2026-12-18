"""Build voice agents in Python on the Obey Voice engine."""

from ._modelhost import Message
from .agent import Agent
from .audio import INPUT_RATE, Audio
from .errors import (
    EngineNotFound,
    LaunchError,
    ObeyVoiceError,
    ProtocolError,
    SessionClosed,
    ToolError,
    TurnFailed,
    UnsupportedEngine,
)
from .events import (
    AudioChunk,
    AudioReset,
    EngineError,
    Event,
    SpeechStarted,
    TextDelta,
    ToolFinished,
    ToolStarted,
    UnknownEvent,
    UserInput,
)
from .session import Reply, Session, Turn
from .sync import SyncSession
from .tools import Tool, tool

__all__ = [
    "INPUT_RATE",
    "Agent",
    "Audio",
    "AudioChunk",
    "AudioReset",
    "EngineError",
    "EngineNotFound",
    "Event",
    "LaunchError",
    "Message",
    "ObeyVoiceError",
    "ProtocolError",
    "Reply",
    "Session",
    "SessionClosed",
    "SpeechStarted",
    "SyncSession",
    "TextDelta",
    "Tool",
    "ToolError",
    "ToolFinished",
    "ToolStarted",
    "Turn",
    "TurnFailed",
    "UnknownEvent",
    "UnsupportedEngine",
    "UserInput",
    "tool",
]
