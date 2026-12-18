"""What happens during a turn, in order."""

from __future__ import annotations

import base64
import binascii
import json
import struct
from dataclasses import dataclass, field
from typing import Any

from ._toolhost import PREFIX
from .errors import ProtocolError


@dataclass(frozen=True, kw_only=True)
class Event:
    """Base class. raw is the engine's own message, empty for binary audio."""

    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class UserInput(Event):
    """What the engine took as the user's words."""

    text: str


@dataclass(frozen=True)
class TextDelta(Event):
    """A piece of the reply as the model writes it. Reply.text is the final text."""

    text: str


@dataclass(frozen=True)
class SpeechStarted(Event):
    """Speech for this sentence is being sent."""

    text: str


@dataclass(frozen=True)
class AudioChunk(Event):
    """Mono 16-bit little-endian PCM to play."""

    pcm: bytes = field(repr=False)
    sample_rate: int


@dataclass(frozen=True)
class AudioReset(Event):
    """The reply was interrupted: drop any audio not yet played."""


@dataclass(frozen=True)
class ToolStarted(Event):
    id: str
    name: str


@dataclass(frozen=True)
class ToolFinished(Event):
    """preview is the start of what the model read; ok is False when the tool failed."""

    id: str
    name: str
    preview: str
    ok: bool


@dataclass(frozen=True)
class EngineError(Event):
    """Something failed. The turn may still finish with a reply."""

    stage: str
    message: str


@dataclass(frozen=True)
class UnknownEvent(Event):
    """An engine event this SDK version has no class for. See raw."""

    type: str


def decode(message: str | bytes) -> Event:
    """Read one WebSocket message."""
    if isinstance(message, bytes):
        return _decode_audio(message)
    try:
        raw = json.loads(message)
        kind = raw["type"]
    except (ValueError, KeyError, TypeError) as error:
        raise ProtocolError("the engine sent a message that is not an event") from error
    match kind:
        case "user_input":
            return UserInput(_text(raw, "text"), raw=raw)
        case "response_delta":
            return TextDelta(_text(raw, "text"), raw=raw)
        case "speaking_started":
            return SpeechStarted(_text(raw, "text"), raw=raw)
        case "audio_chunk":
            try:
                pcm = base64.b64decode(raw["data"], validate=True)
                return AudioChunk(pcm, int(raw["sample_rate"]), raw=raw)
            except (KeyError, TypeError, ValueError, binascii.Error) as error:
                raise ProtocolError("the engine sent an unreadable audio chunk") from error
        case "audio_reset":
            return AudioReset(raw=raw)
        case "tool_call_started":
            return ToolStarted(_text(raw, "id"), _tool_name(raw), raw=raw)
        case "tool_call_finished":
            ok = raw.get("status", "succeeded") == "succeeded" and not raw.get("err")
            return ToolFinished(
                _text(raw, "id"), _tool_name(raw), _text(raw, "preview"), ok, raw=raw
            )
        case "error":
            return EngineError(_text(raw, "stage"), _text(raw, "message"), raw=raw)
        case _:
            return UnknownEvent(str(kind), raw=raw)


def _text(raw: dict[str, Any], key: str) -> str:
    value = raw.get(key)
    return value if isinstance(value, str) else ""


def _tool_name(raw: dict[str, Any]) -> str:
    return _text(raw, "name").removeprefix(PREFIX)


def _decode_audio(frame: bytes) -> AudioChunk:
    if frame[:4] != b"OVA1" or len(frame) < 16 or len(frame) % 2:
        raise ProtocolError("the engine sent an unreadable audio frame")
    (rate,) = struct.unpack_from("<I", frame, 4)
    if rate == 0:
        raise ProtocolError("the engine sent audio without a sample rate")
    return AudioChunk(frame[16:], rate)
