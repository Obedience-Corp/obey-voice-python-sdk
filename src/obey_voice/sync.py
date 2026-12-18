"""A session for code that does not use asyncio."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine, Iterator
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self, TypeVar

from .audio import Audio
from .errors import SessionClosed
from .events import Event
from .session import Reply, Session, Turn

if TYPE_CHECKING:
    from .agent import Agent

T = TypeVar("T")


class SyncSession:
    """A conversation whose calls block. Tools and respond run on another thread."""

    def __init__(self, agent: Agent) -> None:
        self._agent = agent
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: Session | None = None

    def __enter__(self) -> Self:
        if self._loop is not None:
            raise SessionClosed("a session can be used once; make another")
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="obey-voice", daemon=True
        )
        self._thread.start()
        try:
            self._session = self._run(self._open())
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

    def ask(self, text: str) -> Reply:
        """Say something to the agent in writing and wait for the reply."""
        return self._run(self._finish(lambda session: session.ask(text)))

    def listen(self, audio: Audio | bytes) -> Reply:
        """Say something to the agent out loud and wait for the reply."""
        return self._run(self._finish(lambda session: session.listen(audio)))

    def stream(self, text: str) -> Iterator[Event]:
        """Say something in writing and yield events as they happen.

        Leaving the loop early interrupts the turn.
        """

        async def begin() -> tuple[Turn, Any]:
            turn = self._open_session().ask(text)
            return turn, aiter(turn)

        async def following(events: Any) -> Event | None:
            event: Event | None = await anext(events, None)
            return event

        turn, events = self._run(begin())
        finished = False
        try:
            while (event := self._run(following(events))) is not None:
                yield event
            finished = True
        finally:
            if not finished and self._session is not None:
                self._run(turn.interrupt())

    def synthesize(self, text: str) -> Audio:
        """Speak exact text in the agent's voice. It is not part of the conversation."""
        return self._run(self._open_session().synthesize(text))

    def clear(self) -> None:
        """Forget the conversation so far."""
        self._run(self._open_session().clear())

    def close(self) -> None:
        """End the conversation and stop the engine process."""
        session, self._session = self._session, None
        if session is not None:
            try:
                self._run(session.close())
            finally:
                self._stop()

    async def _open(self) -> Session:
        return await self._agent.session().__aenter__()

    async def _finish(self, start: Any) -> Reply:
        reply: Reply = await start(self._open_session())
        return reply

    def _open_session(self) -> Session:
        if self._session is None:
            raise SessionClosed("the session is not open")
        return self._session

    def _run(self, work: Coroutine[Any, Any, T]) -> T:
        if self._loop is None or not self._loop.is_running():
            work.close()
            raise SessionClosed("the session is not open")
        future = asyncio.run_coroutine_threadsafe(work, self._loop)
        try:
            return future.result()
        except BaseException:
            future.cancel()
            raise

    def _stop(self) -> None:
        assert self._loop is not None
        assert self._thread is not None
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self._loop.close()
