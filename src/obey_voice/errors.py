"""Errors raised by the SDK. Every one derives from ObeyVoiceError."""

from __future__ import annotations


class ObeyVoiceError(Exception):
    """Base class of every error the SDK raises."""


class EngineNotFound(ObeyVoiceError):
    """The obey-voice program is not installed, or not at the given path."""


class UnsupportedEngine(ObeyVoiceError):
    """The installed obey-voice lacks something the SDK needs."""


class LaunchError(ObeyVoiceError):
    """The engine could not be set up, or stopped before it was ready."""


class ProtocolError(ObeyVoiceError):
    """The engine sent something the SDK cannot read."""


class SessionClosed(ObeyVoiceError):
    """The session has ended, or the connection to the engine was lost."""


class TurnFailed(ObeyVoiceError):
    """A turn ended without an answer. The cause is set when your code raised it."""


class ToolError(ObeyVoiceError):
    """Raise this in a tool to tell the model what went wrong, in your words."""
