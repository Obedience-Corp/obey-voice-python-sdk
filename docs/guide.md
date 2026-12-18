# Guide

## Sessions

`agent.session()` is one conversation. Opening it starts an `obey-voice serve`
process of its own: on loopback only, silent, in a temporary home that is
deleted when the session closes. It does not read or change your Obey Voice
settings, personas, timers or conversations. Only the speech models folder is
shared, so nothing is downloaded twice. On a machine without those models the
first session downloads them and takes that much longer to open.

Keep a session open for a whole conversation. Each one loads its own speech
models, so opening one per question is slow, and many at once use memory.

Closing the session stops the process, also when your code raises or is
cancelled. If Python itself is killed, the process can outlive it.

## Turns

`ask(text)` and `listen(audio)` each return a `Turn`, which starts by itself.
Turns run one at a time, in order.

```python
reply = await session.ask("Hello")  # wait for the whole reply

turn = session.ask("Hello")  # or follow it
async for event in turn:
    match event:
        case TextDelta(text=text):
            print(text, end="")
        case AudioChunk(pcm=pcm, sample_rate=rate):
            play(pcm, rate)
        case ToolStarted(name=name):
            print(f"[{name}]")
reply = await turn
```

`Reply` has `text`, `heard` (the user's words), `audio`, `tools`, `outcome`
(`"completed"`, `"interrupted"` or `"no_speech"`) and `errors`, which lists
problems the engine recovered from. A turn with no answer raises `TurnFailed`.

- The engine produces speech faster than it plays, so a turn can end while you
  are still playing it. Stop your own player to cut that off. The model then
  still believes it said the whole reply.
- `await turn.interrupt()` stops a turn that is still running or waiting. On
  `AudioReset`, drop audio you have not played.
- A live source that stops sending audio for about ten seconds, or never ends,
  raises `TurnFailed`. Keep sending silence while nobody speaks.
- Cancelling an `await` on a turn, as `asyncio.wait_for` does, interrupts it.
  Leaving the `async for` early does not.

## Listening

Audio in is 16 kHz mono 16-bit PCM. Other rates are refused, not converted.
`listen()` takes an `Audio`, `bytes`, or an async iterable of `bytes`. With an
iterable, the engine ends the turn after a pause and the rest is not read; the
pause is the `vad_silence_duration` setting.

`examples/microphone.py` shows a whole spoken conversation. The SDK itself has
no microphone or speaker code.

## Tools

```python
from typing import Annotated, Literal
from obey_voice import ToolError


async def book(
    room: Annotated[str, "The room's name"],
    hours: int,
    layout: Literal["theatre", "board"] = "board",
) -> str:
    """Book a meeting room. Ask for the length before calling it."""
    if hours > 8:
        raise ToolError("rooms can be booked for at most 8 hours")
    return f"{room} is booked for {hours} hours"
```

- The name, docstring and type hints are what the model sees. Supported types:
  `str`, `int`, `float`, `bool`, `list`, `dict`, `Literal`, `Enum`, and any of
  them `| None`. `@tool(name=..., description=...)` overrides the name or text.
- Arguments are checked first; the model is told what was wrong and the
  function is not called.
- Return text, or anything JSON can hold. `None` reads as "done".
- Raise `ToolError` to tell the model something. Any other exception is logged
  to the `obey_voice` logger, and the model only reads "the tool failed".
- A plain function runs on a worker thread, so use locks for shared state. One
  that passes `tool_timeout` is reported to the model as timed out, but Python
  cannot stop the thread.
- **A tool runs without asking anyone.** What the model asks for comes from
  whoever is talking to it, so check arguments as you would any user input.

Only your tools are offered. The engine's shell, file and web tools are not.

## Your own model

```python
from collections.abc import AsyncIterator

from obey_voice import Agent, Message


async def respond(messages: list[Message]) -> AsyncIterator[str]:
    async for piece in my_model([(m.role, m.content) for m in messages]):
        yield piece


agent = Agent("Robin", "Be brief.", respond=respond)
```

`messages` starts with the system message: your instructions and the engine's
advice on writing for speech. Sentences are spoken as soon as they are
complete. When the user interrupts, the generator is cancelled where it waits.
If it raises, the turn raises `TurnFailed` with your exception as the cause.

Call tools inside `respond`; `tools=` works only with `model=`.

The engine may call `respond` again for one turn, for example when an answer
was empty or repeated itself. Don't treat a call as proof of a new turn.

## Voices and settings

`voice` is a voice of `speech_engine`, which is Kokoro unless you change it;
`obey-voice voices` lists them. `settings=` takes any other key from Obey
Voice's configuration guide, such as `{"vad_silence_duration": 0.8}`. The
session decides some keys itself and refuses them there.

`session.synthesize(text)` speaks exact text, such as a greeting. The model
does not see it. It starts a separate program, so prepare greetings early.

## Errors

| Error | Meaning |
|---|---|
| `EngineNotFound` | No `obey-voice` program |
| `UnsupportedEngine` | The engine is too old for the SDK |
| `LaunchError` | The engine refused the configuration or stopped early |
| `SessionClosed` | The session ended, or the engine died. A turn in progress is not retried |
| `TurnFailed` | The turn ended without an answer |
| `ProtocolError` | The engine sent something unreadable |

All derive from `ObeyVoiceError`.
