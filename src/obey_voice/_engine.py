"""Runs one private obey-voice serve process in a temporary home."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import ssl
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import EngineNotFound, LaunchError, UnsupportedEngine

_INSTALL = Path(".obey/agents/voice/obey-voice")
_STOP_SECONDS = 10
_REQUIRED = "custom_agent"

#: Settings a session decides itself.
RESERVED = frozenset(
    {
        "active_persona",
        "agent_name",
        "brain_provider",
        "custom_agent",
        "models_dir",
        "ollama_host",
        "ollama_model",
        "persona",
        "remote_tools_enabled",
        "tool_command_timeout",
        "tts_provider",
        "voice_timers",
        "voice_tools_enabled",
    }
)


@dataclass(frozen=True)
class EngineConfig:
    """What the engine is told about an agent."""

    name: str
    instructions: str
    model: str
    ollama_host: str | None
    voice: str | None
    speech_engine: str
    tools: dict[str, Any] | None
    tool_timeout: int
    settings: Mapping[str, Any]
    models_dir: str | None


@dataclass(frozen=True)
class Address:
    url: str
    token: str = field(repr=False)
    tls: ssl.SSLContext = field(repr=False)


class Engine:
    def __init__(self, binary: str | os.PathLike[str] | None) -> None:
        wanted = os.fspath(binary) if binary is not None else "obey-voice"
        found = shutil.which(wanted)
        if found is None:
            raise EngineNotFound(
                f"{wanted} was not found. Install Obey Voice, or pass engine= with its path."
            )
        self._binary = os.path.abspath(found)
        self._home = Path(tempfile.mkdtemp(prefix="obey-voice-sdk-"))
        self._log = self._home / "engine.log"
        self._env: dict[str, str] = {}
        self._process: asyncio.subprocess.Process | None = None

    async def start(self, config: EngineConfig) -> Address:
        self._env = {**os.environ, "HOME": str(self._home)}
        schema = await self._command("config", "schema", "--json")
        keys = {key["key"]: key.get("env") for key in json.loads(schema)["keys"]}
        if _REQUIRED not in keys:
            raise UnsupportedEngine(
                f"{self._binary} has no {_REQUIRED} setting, which keeps its built-in shell and "
                "file tools away from your agent. Update Obey Voice to v0.7.0 or later."
            )
        for key in config.settings:
            if key in RESERVED:
                raise ValueError(f"setting {key!r} is decided by the session")
            if key not in keys:
                raise ValueError(f"{self._binary} has no setting {key!r}")
        self._env = self._environment(config, {name for name in keys.values() if name})
        for key, value in {
            "remote_tools_enabled": config.tools is not None,
            **config.settings,
        }.items():
            text = value if isinstance(value, str) else json.dumps(value)
            await self._command("config", "set", key, text)
        await self._define_agent(config)
        return await self._serve()

    def _environment(self, config: EngineConfig, setting_names: set[str]) -> dict[str, str]:
        """The caller's environment without its Obey Voice settings."""
        env = {name: value for name, value in os.environ.items() if name not in setting_names}
        models = config.models_dir or os.environ.get("MODELS_DIR")
        host = config.ollama_host or os.environ.get("OLLAMA_HOST")
        env |= {
            "HOME": str(self._home),
            "MODELS_DIR": models or str(Path.home() / ".cache/obey-voice/models"),
            "CUSTOM_AGENT": "true",
            "BRAIN_PROVIDER": "ollama",
            "OLLAMA_MODEL": config.model,
            "TTS_PROVIDER": config.speech_engine,
            "TOOL_COMMAND_TIMEOUT": str(config.tool_timeout),
            "VOICE_TIMERS": "false",
        }
        if host:
            env["OLLAMA_HOST"] = host
        return env

    async def _define_agent(self, config: EngineConfig) -> None:
        prompt = self._home / "instructions.txt"
        prompt.write_text(config.instructions, encoding="utf-8")
        created = await self._command(
            "persona", "create", config.name, "--prompt-file", str(prompt), "--json"
        )
        # A new persona starts as a copy of a shipped one, speech and model included.
        chosen = {
            "--brain-provider": "ollama",
            "--brain-model": config.model,
            "--tts-provider": config.speech_engine,
            "--voice": config.voice or "",
        }
        flags = [part for pair in chosen.items() for part in pair]
        await self._command("persona", "edit", _persona_id(created), *flags, "--json")
        if config.tools is not None:
            path = self._home / _INSTALL / "mcp.json"
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with open(descriptor, "w", encoding="utf-8") as file:
                json.dump(config.tools, file)

    async def _command(self, *arguments: str, stdin: bytes | None = None) -> bytes:
        process = await asyncio.create_subprocess_exec(
            self._binary,
            *arguments,
            env=self._env,
            cwd=self._home,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await process.communicate(stdin or b"")
        except asyncio.CancelledError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
            raise
        if process.returncode:
            detail = _tail(err.decode(errors="replace")) or _tail(out.decode(errors="replace"))
            raise LaunchError(f"obey-voice {' '.join(arguments[:2])} failed: {detail}")
        return out

    async def _serve(self) -> Address:
        flags = ("--bind", "127.0.0.1", "--port", "0", "--no-mdns", "--no-voice", "--banner-json")
        with open(self._log, "wb") as log:
            self._process = await asyncio.create_subprocess_exec(
                self._binary,
                "serve",
                *flags,
                env=self._env,
                cwd=self._home,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=log,
            )
        assert self._process.stdout is not None
        # No time limit: a first run downloads the speech models.
        while line := await self._process.stdout.readline():
            try:
                ready = json.loads(line)
            except ValueError:
                continue
            if ready.get("event") == "ready":
                return self._address(ready)
        code = await self._process.wait()
        detail = _tail(self._log.read_text(errors="replace"))
        raise LaunchError(f"obey-voice serve stopped before it was ready (exit {code}): {detail}")

    def _address(self, ready: dict[str, Any]) -> Address:
        try:
            certificate = ssl.PEM_cert_to_DER_cert(
                (self._home / _INSTALL / "serve/cert.pem").read_text()
            )
            address = f"wss://{ready['binds'][0]}/v1/stream"
            token, fingerprint = ready["token"], ready["fingerprint"]
        except (OSError, ValueError, LookupError) as error:
            raise LaunchError("obey-voice serve did not report a usable address") from error
        if hashlib.sha256(certificate).hexdigest() != fingerprint.replace(":", "").lower():
            raise LaunchError("obey-voice serve reported a certificate other than its own")
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        tls.check_hostname = False  # the one trusted certificate is this process's own
        tls.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
        tls.load_verify_locations(cadata=certificate)
        return Address(address, token, tls)

    async def render(self, text: str) -> Path:
        """Speak text to a WAV file in the private home. The caller removes it."""
        descriptor, name = tempfile.mkstemp(suffix=".wav", dir=self._home)
        os.close(descriptor)
        try:
            await self._command(
                "render", "--stdin", "--overwrite", "--out", name, stdin=text.encode()
            )
        except BaseException:
            os.unlink(name)
            raise
        return Path(name)

    async def stop(self) -> None:
        process = self._process
        if process is not None and process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), _STOP_SECONDS)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
        shutil.rmtree(self._home, ignore_errors=True)


def _persona_id(created: bytes) -> str:
    value = json.loads(created)
    ident = value.get("id") or (value.get("persona") or {}).get("id")
    if not isinstance(ident, str):
        raise LaunchError("obey-voice persona create did not report an id")
    return ident


def _tail(text: str) -> str:
    return " ".join(line.strip() for line in text.splitlines() if line.strip())[-600:]
