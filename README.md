# Obey Voice Python SDK

Build voice agents in Python. You write the instructions and the functions;
[Obey Voice](https://github.com/Obedience-Corp/obey-voice) listens, works out
when the speaker has finished, runs the model, and speaks the answer. Speech
recognition, speech and the Ollama models run on your own machine.

```python
import asyncio
from obey_voice import Agent, Audio


def check_stock(item: str) -> str:
    """Look up how many of an item are in stock."""
    return f"4 of {item}"


agent = Agent(
    "Robin",
    "You run the stock room of a small cafe. Be brief.",
    model="qwen3:8b",  # any Ollama model that supports tool calls
    tools=[check_stock],
)


async def main() -> None:
    async with agent.session() as session:
        reply = await session.ask("Do we have oat milk?")  # typed
        print(reply.text)
        reply.audio.save_wav("reply.wav")

        question = Audio.from_wav("question.wav")  # spoken, 16 kHz mono
        reply = await session.listen(question)
        print(reply.heard, "->", reply.text)


asyncio.run(main())
```

Without asyncio:

```python
with agent.sync_session() as session:
    print(session.ask("Do we have oat milk?").text)
```

## Requirements

- Python 3.11 or later, on macOS or Linux.
- Obey Voice on `PATH`, in a version with the `custom_agent` setting
  and its fixes
  ([#616](https://github.com/Obedience-Corp/obey-voice/pull/616),
  [#617](https://github.com/Obedience-Corp/obey-voice/pull/617)).
  **No release has it yet.** The SDK refuses an older engine, because that
  engine would offer its own shell and file tools to your agent's model.
- [Ollama](https://ollama.com) with a model, unless you bring your own with
  `respond`.

The SDK is not on PyPI yet. Install it from a checkout with `uv pip install .`.

## What you can do

- **Give the agent tools.** Any typed, documented Python function, sync or
  async. It runs in your process.
- **Bring your own model.** Pass `respond=`, an async function that gets the
  conversation and yields text. It can call any API.
- **Stream.** Iterate a turn for text, tool calls and audio as they happen.
- **Use a live microphone.** Give `listen()` an async iterable of audio; the
  engine ends the turn when the speaker stops.
- **Interrupt.** `await turn.interrupt()`.
- **Hold several conversations.** Each session is separate from the others and
  from your own Obey Voice app.

The [guide](docs/guide.md) covers each of these. Runnable programs are in
[examples](examples): a typed chat with tools, your own model, and a
microphone conversation.

## Development

```sh
just lint
just test unit
just test live /path/to/obey-voice   # a real engine, silent, with a scripted model
just build
```

Apache-2.0. Obey Voice itself is AGPL-3.0; the SDK runs it as a separate
program.
