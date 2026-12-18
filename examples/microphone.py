"""Talk to an agent through this computer's microphone and speaker. Use headphones.

    uv run --with sounddevice python examples/microphone.py MODEL

The engine decides when you have finished speaking. Ctrl+C ends the conversation.
"""

import asyncio
import contextlib
import sys
from collections.abc import AsyncIterator
from typing import Any

import sounddevice

from obey_voice import INPUT_RATE, Agent, Audio, AudioChunk, UserInput


async def microphone() -> AsyncIterator[bytes]:
    loop = asyncio.get_running_loop()
    heard: asyncio.Queue[bytes] = asyncio.Queue()

    def received(data: Any, *_: Any) -> None:
        loop.call_soon_threadsafe(heard.put_nowait, bytes(data))

    with sounddevice.RawInputStream(
        samplerate=INPUT_RATE, channels=1, dtype="int16", blocksize=1600, callback=received
    ):
        while True:
            yield await heard.get()


class Speaker:
    """Plays chunks in order on a thread, so the event loop stays free."""

    def __init__(self) -> None:
        self._stream: Any = None
        self._rate = 0

    async def play(self, audio: Audio | AudioChunk) -> None:
        if audio.sample_rate != self._rate:
            await self.finish()
            self._rate = audio.sample_rate
            self._stream = sounddevice.RawOutputStream(
                samplerate=self._rate, channels=1, dtype="int16"
            )
            self._stream.start()
        await asyncio.to_thread(self._stream.write, audio.pcm)

    async def finish(self) -> None:
        if self._stream is not None:
            await asyncio.to_thread(self._stream.stop)
            self._stream.close()
        self._stream, self._rate = None, 0


async def main(model: str) -> None:
    agent = Agent("Robin", "You are a friendly, brief conversation partner.", model=model)
    speaker = Speaker()
    async with agent.session() as session:
        await speaker.play(await session.synthesize("Hi, I'm Robin. What's on your mind?"))
        await speaker.finish()
        while True:
            async for event in session.listen(microphone()):
                if isinstance(event, UserInput):
                    print("you>", event.text)
                elif isinstance(event, AudioChunk):
                    await speaker.play(event)
            await speaker.finish()


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main(sys.argv[1]))
