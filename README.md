<h1 align="center">Obey Voice Python SDK</h1>

<p align="center">
  <strong>Build voice agents in Python.</strong><br>
  You write the instructions and the functions. <a href="https://github.com/Obedience-Corp/obey-voice">Obey Voice</a> does the listening and the talking.
</p>

<p align="center">
  <a href="https://pypi.org/project/obey-voice-sdk/"><img src="https://img.shields.io/pypi/v/obey-voice-sdk?color=3775A9&amp;logo=pypi&amp;logoColor=white" alt="PyPI version"></a>
  <a href="https://github.com/Obedience-Corp/obey-voice-python-sdk/actions/workflows/ci.yml"><img src="https://github.com/Obedience-Corp/obey-voice-python-sdk/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://github.com/Obedience-Corp/obey-voice-python-sdk/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11+"></a>
  <a href="https://github.com/Obedience-Corp/obey-voice-python-sdk#install"><img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Linux-555" alt="Platforms: macOS and Linux"></a>
  <a href="https://github.com/Obedience-Corp/obey-voice-python-sdk/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <a href="https://github.com/Obedience-Corp/festival"><img src="https://img.shields.io/badge/built%20with-Festival-7c3aed.svg" alt="Built with Festival"></a>
</p>

<p align="center">
  Local speech recognition and speech · your functions as tools · any model you like
</p>

<p align="center">
  <a href="https://github.com/Obedience-Corp/obey-voice-python-sdk#install">Install</a> ·
  <a href="https://github.com/Obedience-Corp/obey-voice-python-sdk#quick-start">Quick start</a> ·
  <a href="https://github.com/Obedience-Corp/obey-voice-python-sdk#what-you-can-do">What you can do</a> ·
  <a href="https://github.com/Obedience-Corp/obey-voice-python-sdk/blob/main/docs/guide.md">Guide</a> ·
  <a href="https://github.com/Obedience-Corp/obey-voice-python-sdk/tree/main/examples">Examples</a> ·
  <a href="https://github.com/Obedience-Corp/obey-voice-python-sdk#obey-voice">Obey Voice</a> ·
  <a href="https://github.com/Obedience-Corp/obey-voice-python-sdk#built-with-festival">Festival</a>
</p>

## Install

```sh
brew install obedience-corp/tap/obey-voice   # the voice engine
pip install obey-voice-sdk                   # this package
```

You need:

- **Python 3.11 or later**, on macOS or Linux.
- **[Obey Voice](https://github.com/Obedience-Corp/obey-voice) v0.7.0 or later** on `PATH`. The SDK refuses an older
  engine, because that engine would offer its own shell and file tools to your
  agent's model.
- **[Ollama](https://ollama.com) with a model**, unless you bring your own with
  `respond`. We recommend `qwen4`: a 37 GB download that uses about 25 GB of memory.
  Smaller models, such as `qwen3:8b`, sometimes answer without calling your tools.

## Quick start

```python
import asyncio
from obey_voice import Agent, Audio


def check_stock(item: str) -> str:
    """Look up how many of an item are in stock."""
    return f"4 of {item}"


agent = Agent(
    "Robin",
    "You run the stock room of a small cafe. Be brief.",
    model="qwen4",  # or any Ollama model that supports tool calls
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

## What you can do

| | |
|---|---|
| **Give the agent tools** | Any typed, documented Python function, sync or async. It runs in your process. |
| **Bring your own model** | Pass `respond=`, an async function that gets the conversation and yields text. It can call any API. |
| **Stream** | Iterate a turn for text, tool calls and audio as they happen. |
| **Use a live microphone** | Give `listen()` an async iterable of audio. The engine ends the turn when the speaker stops. |
| **Interrupt** | `await turn.interrupt()` stops a turn. |
| **Hold several conversations** | Each session is separate from the others and from your own Obey Voice app. |

The [guide](https://github.com/Obedience-Corp/obey-voice-python-sdk/blob/main/docs/guide.md) covers each of these. Runnable
programs are in [examples](https://github.com/Obedience-Corp/obey-voice-python-sdk/tree/main/examples):

- [`chat.py`](https://github.com/Obedience-Corp/obey-voice-python-sdk/blob/main/examples/chat.py): a typed chat with tools
- [`own_model.py`](https://github.com/Obedience-Corp/obey-voice-python-sdk/blob/main/examples/own_model.py): your own model
- [`microphone.py`](https://github.com/Obedience-Corp/obey-voice-python-sdk/blob/main/examples/microphone.py): a spoken conversation

## How it works

Each session starts its own private Obey Voice process, reachable only from your
machine. It recognizes the speech, works out when the speaker has finished, runs
the model and speaks the answer. Your agent gets your instructions and your
tools, and none of the engine's own. When the session closes, the process and
its files are gone.

Speech recognition and speech run on your machine. What the model sees stays
there too with a local Ollama model; with `respond=`, it goes where you send it.

## Obey Voice

<p align="center">
  <a href="https://github.com/Obedience-Corp/obey-voice"><img src="https://raw.githubusercontent.com/Obedience-Corp/obey-voice/main/docs/images/desktop-home.png" alt="Obey Voice desktop app with recent conversations" width="800"></a>
</p>

The engine under this SDK is also an app you can use today.
[Obey Voice](https://github.com/Obedience-Corp/obey-voice) is a local-first voice app for macOS and Linux:

- **Group voice chat** with several AI agents, each with its own voice and model
- **Audiobooks** from EPUB and PDF files
- **Meeting notes** with live transcripts and speaker labels
- **Speech for scripts**, from the command line

**[Get Obey Voice →](https://github.com/Obedience-Corp/obey-voice#install)**

## Built with Festival

This SDK was planned and built by AI agents with [Festival](https://github.com/Obedience-Corp/festival), the vibe
engineering framework from Obedience Corp. Festival gives your agents a plan to
follow, shared context across sessions, and review gates that check the evidence
before work moves on. Plans, decisions and progress stay in files and Git.

```sh
brew install --cask obedience-corp/tap/festival   # macOS
npm install -g @obedience-corp/festival           # macOS or Linux
```

**[See how Festival works →](https://github.com/Obedience-Corp/festival)** · [fest.build](https://fest.build)

## Development

```sh
just lint
just test unit
just test live /path/to/obey-voice   # a real engine, silent, with a scripted model
just build
```

[Issues](https://github.com/Obedience-Corp/obey-voice-python-sdk/issues) · [Apache-2.0 license](https://github.com/Obedience-Corp/obey-voice-python-sdk/blob/main/LICENSE). Obey Voice
itself is AGPL-3.0; the SDK runs it as a separate program.

---

<p align="center">
  Built by <a href="https://obediencecorp.com">Obedience Corp</a> ·
  <a href="https://github.com/Obedience-Corp">GitHub</a>
</p>
