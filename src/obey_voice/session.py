"""A running conversation with an agent."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Generator
from dataclasses import dataclass
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, WebSocketException

from ._engine import Engine, EngineConfig
from ._modelhost import MODEL_NAME, ModelHost
from ._toolhost import ToolHost
from .audio import INPUT_RATE, Audio, join
from .errors import LaunchError, ObeyVoiceError, SessionClosed, TurnFailed
from .events import (
    AudioChunk,
    AudioReset,
    EngineError,
    Event,
    ToolFinished,
    UnknownEvent,
    UserInput,
    decode,
)

if TYPE_CHECKING:
    from .agent import Agent

log = logging.getLogger("obey_voice")

_FRAME = INPUT_RATE // 10 * 2
_FRAME_PAUSE = 0.025
_MAX_FRAME = 32 * 1024
_LATE_AUDIO_SECONDS = 2.0
_LATE_ERROR_SECONDS = 0.25


@dataclass(frozen=True)
class Reply:
    """A finished turn."""

    #: What the agent answered. Empty when it heard nothing or was interrupted early.
    text: str
    #: The user's words as the engine took them.
    heard: str
    #: The whole spoken reply, or None when nothing was spoken.
    audio: Audio | None
    #: The tools the model used, in order.
    tools: tuple[ToolFinished, ...]
    #: "completed", "interrupted" or "no_speech".
    outcome: str
    #: Failures the engine recovered from.
    errors: tuple[EngineError, ...]

    @property
    def interrupted(self) -> bool:
        return self.outcome == "interrupted"


class Turn:
    """One exchange. Await it for the Reply, or iterate it for events as they happen.

    A turn runs on its own: leaving the loop early does not stop it. Use
    interrupt(). Cancelling an await on it interrupts it.
    """

    def __init__(self, session: Session, start: Callable[[Turn], Awaitable[None]]) -> None:
        self._session = session
        self._start = start
        self._events: asyncio.Queue[Event | None] = asyncio.Queue()
        self._seen: list[Event] = []
        self._sent = False
        self._started = asyncio.Event()
        self._hearing_over = asyncio.Event()
        self._speech_settled = asyncio.Event()
        self._ended = asyncio.Event()
        self._interrupting = False
        self._interrupted = False
        self._outcome = ""
        self._text = ""
        self._segments = 0
        self._failure: BaseException | None = None
        self._feeder: asyncio.Task[None] | None = None
        self._task = asyncio.create_task(self._run())
        self._task.add_done_callback(_retrieve)

    def __await__(self) -> Generator[Any, None, Reply]:
        return self._wait().__await__()

    async def _wait(self) -> Reply:
        try:
            return await asyncio.shield(self._task)
        except asyncio.CancelledError:
            if not self._task.done():
                await self.interrupt()
            raise

    async def __aiter__(self) -> AsyncIterator[Event]:
        while (event := await self._events.get()) is not None:
            yield event
        self._events.put_nowait(None)
        await asyncio.shield(self._task)

    async def interrupt(self) -> None:
        """Stop this turn. It ends with what was said so far."""
        self._interrupting = True
        if self._started.is_set() and not self._ended.is_set() and not self._interrupted:
            self._interrupted = True
            await self._session._send({"type": "interrupt"})

    async def _run(self) -> Reply:
        session = self._session
        try:
            async with session._lock:
                if self._interrupting:
                    return Reply("", "", None, (), "interrupted", ())
                session._check_open()
                session._turn = self
                try:
                    await self._start(self)
                    await self._ended.wait()
                    if self._failure is None:
                        await self._settle()
                finally:
                    session._turn = None
                    if self._feeder is not None:
                        self._feeder.cancel()
                        await asyncio.gather(self._feeder, return_exceptions=True)
            return self._reply()
        finally:
            self._events.put_nowait(None)

    async def _settle(self) -> None:
        """Audio and events reach the client on separate queues."""
        with contextlib.suppress(TimeoutError):
            if self._outcome in ("completed", "interrupted", "timed_out"):
                if self._segments > 0:
                    await asyncio.wait_for(self._speech_settled.wait(), _LATE_AUDIO_SECONDS)
            else:
                await asyncio.sleep(_LATE_ERROR_SECONDS)

    def _reply(self) -> Reply:
        if self._failure is not None:
            if isinstance(self._failure, ObeyVoiceError):
                raise self._failure
            raise TurnFailed("the audio source failed") from self._failure
        errors = tuple(event for event in self._seen if isinstance(event, EngineError))
        cause = self._session._take_respond_error()
        heard = next((e.text for e in reversed(self._seen) if isinstance(e, UserInput)), "")
        interrupted = self._outcome == "interrupted" or self._interrupted
        if interrupted and not self._interrupted and self._feeder is not None and not heard:
            raise TurnFailed("the engine gave up on the audio: it stopped arriving, or never ended")
        failed = self._outcome not in ("completed", "interrupted", "timed_out")
        if not interrupted and (failed or cause or (errors and not self._text)):
            if cause is not None:
                raise TurnFailed("the agent's respond function failed") from cause
            detail = errors[-1].message if errors else f"the turn ended as {self._outcome!r}"
            raise TurnFailed(detail)
        outcome = "no_speech" if self._outcome == "timed_out" else "completed"
        chunks = [
            Audio(event.pcm, event.sample_rate)
            for event in self._seen
            if isinstance(event, AudioChunk)
        ]
        return Reply(
            text=self._text,
            heard=heard,
            audio=join(chunks),
            tools=tuple(event for event in self._seen if isinstance(event, ToolFinished)),
            outcome="interrupted" if interrupted else outcome,
            errors=errors,
        )

    def _fail(self, error: BaseException) -> None:
        if self._failure is None and not self._ended.is_set():
            self._failure = error
        self._ended.set()

    async def _handle(self, event: Event) -> None:
        if not self._sent:
            return
        self._seen.append(event)
        self._events.put_nowait(event)
        kind = event.type if isinstance(event, UnknownEvent) else ""
        if isinstance(event, EngineError):
            if not event.stage and not self._started.is_set():
                self._fail(TurnFailed(event.message))
            elif event.stage == "turn" and not self._ended.is_set():
                self._outcome = "failed"
                self._ended.set()
            return
        if isinstance(event, UserInput) or (kind, event.raw.get("phase")) == (
            "stt_phase",
            "transcribing",
        ):
            self._hearing_over.set()
        if kind == "response_ready":
            self._text = event.raw.get("response") or ""
        elif kind == "speaking_complete":
            self._segments += 1
            self._speech_settled.clear()
        elif kind == "audio_end":
            self._segments -= 1
        elif isinstance(event, AudioReset):
            self._segments = 0
        elif kind == "turn_metrics":
            self._outcome = event.raw.get("outcome") or "completed"
            self._ended.set()
        if self._segments <= 0:
            self._speech_settled.set()
        if not self._started.is_set():
            self._started.set()
            if self._interrupting:
                await self.interrupt()


def _retrieve(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        task.exception()


class Session:
    """A conversation with an agent, on an engine process of its own.

    Use it as an async context manager: ``async with agent.session() as session``.
    Turns run one at a time, in the order they were made.
    """

    def __init__(self, agent: Agent) -> None:
        self._agent = agent
        self._lock = asyncio.Lock()
        self._turn: Turn | None = None
        self._engine: Engine | None = None
        self._tools: ToolHost | None = None
        self._model: ModelHost | None = None
        self._socket: ClientConnection | None = None
        self._reader: asyncio.Task[None] | None = None
        self._respond_error: Exception | None = None
        self._cleared: asyncio.Future[None] | None = None
        self._closed = False

    async def __aenter__(self) -> Self:
        if self._engine is not None or self._closed:
            raise SessionClosed("a session can be used once; make another with agent.session()")
        agent = self._agent
        try:
            self._engine = Engine(agent.engine)
            if agent.tools:
                self._tools = ToolHost(agent.tools)
                await self._tools.start()
            if agent.respond is not None:
                self._model = ModelHost(agent.respond, self._note_respond_error)
                await self._model.start()
            settings = dict(agent.settings)
            if self._model is not None:
                # The caller's model has its own window; the engine must not
                # ask it to summarize the conversation to fit Ollama's.
                settings = {"ollama_num_ctx": 1 << 20} | settings
            address = await self._engine.start(
                EngineConfig(
                    name=agent.name,
                    instructions=agent.instructions,
                    model=agent.model or MODEL_NAME,
                    ollama_host=self._model.url if self._model else agent.ollama_host,
                    voice=agent.voice,
                    speech_engine=agent.speech_engine,
                    tools=self._tools.mcp_config() if self._tools else None,
                    tool_timeout=agent.tool_timeout,
                    settings=settings,
                    models_dir=agent.models_dir,
                )
            )
            try:
                self._socket = await connect(
                    address.url,
                    ssl=address.tls,
                    additional_headers={"Authorization": f"Bearer {address.token}"},
                    proxy=None,
                    compression=None,
                    max_size=None,
                )
            except (OSError, WebSocketException) as error:
                raise LaunchError(f"could not connect to obey-voice serve: {error}") from error
            await self._send({"type": "audio_output", "mode": "stream", "binary": True})
            self._reader = asyncio.create_task(self._read(self._socket))
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        """End the conversation and stop the engine process."""
        self._closed = True
        if self._turn is not None:
            self._turn._fail(SessionClosed("the session was closed"))
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
        if self._socket is not None:
            await self._socket.close()
        if self._engine is not None:
            await asyncio.shield(self._engine.stop())
        if self._tools is not None:
            await self._tools.close()
        if self._model is not None:
            await self._model.close()

    def ask(self, text: str) -> Turn:
        """Say something to the agent in writing."""
        if not text.strip():
            raise ValueError("text is empty")

        async def start(turn: Turn) -> None:
            turn._sent = True
            await self._send({"type": "text_input", "text": text})

        return Turn(self, start)

    def listen(self, audio: Audio | bytes | AsyncIterable[bytes]) -> Turn:
        """Say something to the agent out loud.

        Give finished audio, or an async iterable of 16 kHz mono 16-bit PCM,
        such as a live microphone. The engine notices when the speaker stops;
        the rest of the iterable is then left unread.
        """
        if isinstance(audio, Audio):
            if audio.sample_rate != INPUT_RATE:
                raise ValueError(f"audio is {audio.sample_rate} Hz; the engine needs {INPUT_RATE}")
            audio = audio.pcm
        if isinstance(audio, bytes) and (not audio or len(audio) % 2):
            raise ValueError("audio must be a whole number of 16-bit samples, and not empty")
        source = _frames(audio) if isinstance(audio, bytes) else audio

        async def start(turn: Turn) -> None:
            turn._sent = True
            await self._send({"type": "voice_start"})
            turn._feeder = asyncio.create_task(self._feed(turn, source))

        return Turn(self, start)

    async def synthesize(self, text: str) -> Audio:
        """Speak exact text in the agent's voice, such as a greeting.

        The model does not see it: it is not part of the conversation.
        """
        self._check_open()
        if not text.strip():
            raise ValueError("text is empty")
        assert self._engine is not None
        path = await self._engine.render(text)
        try:
            return Audio.from_wav(path)
        finally:
            path.unlink(missing_ok=True)

    async def clear(self) -> None:
        """Forget the conversation so far."""
        async with self._lock:
            self._check_open()
            self._cleared = asyncio.get_running_loop().create_future()
            try:
                await self._send({"type": "clear_history"})
                await self._cleared
            finally:
                self._cleared = None

    def _check_open(self) -> None:
        if self._closed or self._socket is None or (self._reader and self._reader.done()):
            raise SessionClosed("the session is not open")

    def _note_respond_error(self, error: Exception) -> None:
        self._respond_error = error

    def _take_respond_error(self) -> Exception | None:
        error, self._respond_error = self._respond_error, None
        return error

    async def _send(self, message: dict[str, Any] | bytes) -> None:
        if self._socket is None:
            raise SessionClosed("the session is not open")
        try:
            data = message if isinstance(message, bytes) else json.dumps(message)
            await self._socket.send(data)
        except ConnectionClosed as error:
            raise SessionClosed("the connection to the engine was lost") from error

    async def _feed(self, turn: Turn, source: AsyncIterable[bytes]) -> None:
        stream = aiter(source)
        reading: asyncio.Future[bytes | None] | None = None
        over = asyncio.create_task(turn._hearing_over.wait())
        try:
            while not over.done():
                reading = asyncio.ensure_future(anext(stream, None))
                await asyncio.wait({reading, over}, return_when=asyncio.FIRST_COMPLETED)
                if not reading.done():
                    return
                chunk = reading.result()
                if chunk is None:
                    await self._send({"type": "voice_end"})
                    return
                for offset in range(0, len(chunk), _MAX_FRAME):
                    await self._send(bytes(chunk[offset : offset + _MAX_FRAME]))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            with contextlib.suppress(SessionClosed):
                await self._send({"type": "interrupt"})
            turn._fail(error)
        finally:
            over.cancel()
            if reading is not None and not reading.done():
                reading.cancel()
                await asyncio.gather(reading, return_exceptions=True)
            if (close := getattr(stream, "aclose", None)) is not None:
                with contextlib.suppress(Exception):
                    await close()

    async def _read(self, socket: ClientConnection) -> None:
        failure: ObeyVoiceError = SessionClosed("the connection to the engine was lost")
        try:
            async for message in socket:
                event = decode(message)
                cleared = isinstance(event, UnknownEvent) and event.type == "conversation_cleared"
                if cleared and self._cleared is not None and not self._cleared.done():
                    self._cleared.set_result(None)
                if self._turn is not None:
                    await self._turn._handle(event)
        except ConnectionClosed:
            pass
        except ObeyVoiceError as error:
            failure = error
        finally:
            if self._turn is not None:
                self._turn._fail(failure)
            if self._cleared is not None and not self._cleared.done():
                self._cleared.set_exception(failure)


async def _frames(pcm: bytes) -> AsyncIterator[bytes]:
    for offset in range(0, len(pcm), _FRAME):
        yield pcm[offset : offset + _FRAME]
        await asyncio.sleep(_FRAME_PAUSE)
