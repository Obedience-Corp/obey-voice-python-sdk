"""A real engine in a temporary home. Silent; the models are scripted."""

import asyncio
import os
import subprocess
from array import array
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest

from obey_voice import (
    Agent,
    Audio,
    AudioChunk,
    EngineNotFound,
    LaunchError,
    Message,
    SessionClosed,
    TextDelta,
    TurnFailed,
)
from scripted_ollama import ScriptedOllama

ENGINE = os.environ.get("OBEY_VOICE_SDK_ENGINE", "")
pytestmark = pytest.mark.skipif(not ENGINE, reason="set OBEY_VOICE_SDK_ENGINE")


@pytest.fixture
def ollama() -> Iterator[ScriptedOllama]:
    server = ScriptedOllama()
    yield server
    server.hold.set()
    server.close()


def clerk(ollama: ScriptedOllama, **options: Any) -> Agent:
    return Agent(
        "Clerk",
        'You are a shop clerk. Never print {user_name} or {"json": 1}.',
        model="m",
        ollama_host=ollama.url,
        engine=ENGINE,
        **options,
    )


def at_16k(audio: Audio) -> bytes:
    """Good enough speech for a test; 24 kHz to 16 kHz."""
    samples = array("h", audio.pcm)
    return array("h", (samples[i * 3 // 2] for i in range(len(samples) * 2 // 3))).tobytes()


def engine_processes() -> set[str]:
    listed = subprocess.run(
        ["pgrep", "-f", f"{ENGINE} serve"], capture_output=True, text=True, check=False
    )
    return set(listed.stdout.split())


def test_agent_with_tools_typed_spoken_and_cleared(ollama: ScriptedOllama) -> None:
    sold: list[list[str]] = []

    def stock(items: list[str]) -> str:
        """Units in stock."""
        sold.append(items)
        return f"{len(items)} kinds"

    async def run() -> None:
        ollama.call = ("agent__stock", {"items": ["widget"]})
        ollama.answer = "We have one kind. Want some?"
        async with clerk(ollama, tools=[stock], voice="am_adam").session() as session:
            events = []
            turn = session.ask("What do you have?")
            async for event in turn:
                events.append(event)
            reply = await turn
            assert (reply.text, reply.heard) == (ollama.answer, "What do you have?")
            assert (reply.outcome, reply.errors) == ("completed", ())
            assert [(t.name, t.ok, t.preview) for t in reply.tools] == [("stock", True, "1 kinds")]
            assert "".join(e.text for e in events if isinstance(e, TextDelta)) == ollama.answer
            assert reply.audio is not None
            assert reply.audio.seconds > 1
            chunks = b"".join(e.pcm for e in events if isinstance(e, AudioChunk))
            assert chunks == reply.audio.pcm

            system = ollama.chats[0]["messages"][0]["content"]
            assert system.startswith(
                'You are a shop clerk. Never print {user_name} or {"json": 1}.'
            )
            assert "Hostname" not in system
            assert [t["function"]["name"] for t in ollama.chats[0]["tools"]] == ["agent__stock"]

            speech = await session.synthesize("How many widgets do we have in stock today?")
            spoken = await session.listen(at_16k(speech))
            assert "widgets" in spoken.heard.lower()
            assert spoken.text == ollama.answer
            assert sold == [["widget"], ["widget"]]

            silent = await session.listen(bytes(32000))
            assert (silent.outcome, silent.text, silent.audio) == ("no_speech", "", None)

            await session.clear()
            await session.ask("Who are you?")
            roles = [m["role"] for m in ollama.chats[-2]["messages"]]
            assert roles == ["system", "user"]

    asyncio.run(run())


def test_engine_ends_a_spoken_turn_when_the_speaker_stops(ollama: ScriptedOllama) -> None:
    async def run() -> None:
        async with clerk(ollama).session() as session:
            speech = at_16k(await session.synthesize("Good morning, is anybody there?"))
            closed = asyncio.Event()

            async def microphone() -> AsyncIterator[bytes]:
                try:
                    for offset in range(0, len(speech), 3200):
                        yield speech[offset : offset + 3200]
                        await asyncio.sleep(0.05)
                    while True:
                        yield bytes(3200)
                        await asyncio.sleep(0.05)
                finally:
                    closed.set()

            reply = await session.listen(microphone())
            assert "morning" in reply.heard.lower()
            assert reply.text == ollama.answer
            assert closed.is_set()
            assert (await session.ask("Again?")).text == ollama.answer

    asyncio.run(run())


def test_interrupting_waiting_and_queued_turns(ollama: ScriptedOllama) -> None:
    async def run() -> None:
        async with clerk(ollama).session() as session:
            ollama.hold.clear()
            first, second = session.ask("Take your time."), session.ask("Never mind.")
            await first.interrupt()
            await second.interrupt()
            assert (await first).interrupted
            assert (await second).interrupted
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(session.ask("Too slow."), 1)
            ollama.hold.set()
            assert (await session.ask("Still there?")).text == ollama.answer
            asked = [chat["messages"][-1]["content"] for chat in ollama.chats]
            assert "Never mind." not in asked

    asyncio.run(run())


def test_respond_answers_and_its_failure_is_the_turns(ollama: ScriptedOllama) -> None:
    conversations: list[list[Message]] = []
    stopped = asyncio.Event()

    async def respond(messages: list[Message]) -> AsyncIterator[str]:
        conversations.append(messages)
        match messages[-1].content:
            case "fail":
                raise RuntimeError("my model is down")
            case "forever":
                try:
                    yield "Well, "
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            case text:
                yield f"You said {text}. "
                yield "That is all."

    async def run() -> None:
        agent = Agent("Echo", "Repeat things.", respond=respond, engine=ENGINE)
        async with agent.session() as session:
            assert (await session.ask("hello")).text == "You said hello. That is all."
            with pytest.raises(TurnFailed) as failure:
                await session.ask("fail")
            assert str(failure.value.__cause__) == "my model is down"
            turn = session.ask("forever")
            async for event in turn:
                if isinstance(event, TextDelta):
                    break
            await turn.interrupt()
            assert (await turn).interrupted
            await asyncio.wait_for(stopped.wait(), 5)
            assert (await session.ask("bye")).text == "You said bye. That is all."
        assert [m.role for m in conversations[0]] == ["system", "user"]
        assert conversations[0][0].content.startswith("Repeat things.")
        assert conversations[-1][1:3] == [
            Message("user", "hello"),
            Message("assistant", "You said hello. That is all."),
        ]

    asyncio.run(run())


def test_sync_session(ollama: ScriptedOllama) -> None:
    session = clerk(ollama).sync_session()
    with session:
        assert session.ask("Hello?").text == ollama.answer
        texts = [e.text for e in session.stream("Hello?") if isinstance(e, TextDelta)]
        assert "".join(texts) == ollama.answer
        for _ in session.stream("Hello?"):
            break
        assert session.ask("Hello?").text == ollama.answer
    with pytest.raises(SessionClosed):
        session.ask("Hello?")


def test_two_sessions_are_two_conversations(ollama: ScriptedOllama) -> None:
    async def run() -> None:
        agent = clerk(ollama)
        async with agent.session() as one, agent.session() as two:
            await asyncio.gather(one.ask("I am first."), two.ask("I am second."))
            await one.ask("Who am I?")
            said = [m["content"] for m in ollama.chats[-1]["messages"] if m["role"] == "user"]
            assert said == ["I am first.", "Who am I?"]

    asyncio.run(run())


def test_nothing_is_left_running_or_on_disk(
    ollama: ScriptedOllama, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    before = engine_processes()

    async def fail() -> None:
        async with clerk(ollama).session() as session:
            assert engine_processes() > before
            turn = session.ask("Hello?")
            raise RuntimeError("caller failed")
        await turn

    with pytest.raises(RuntimeError, match="caller failed"):
        asyncio.run(fail())

    async def cancelled() -> None:
        await asyncio.wait_for(clerk(ollama).session().__aenter__(), 0.5)

    with pytest.raises(TimeoutError):
        asyncio.run(cancelled())
    assert engine_processes() == before
    assert list(tmp_path.iterdir()) == []


def test_engine_death_ends_the_turn(ollama: ScriptedOllama) -> None:
    async def run() -> None:
        async with clerk(ollama).session() as session:
            ollama.hold.clear()
            turn = session.ask("Hello?")
            while not ollama.chats:
                await asyncio.sleep(0.01)
            assert session._engine is not None
            assert session._engine._process is not None
            session._engine._process.kill()
            with pytest.raises(SessionClosed):
                await turn
            with pytest.raises(SessionClosed):
                await session.ask("Hello?")

    asyncio.run(run())


def test_launch_problems_say_what_is_wrong(ollama: ScriptedOllama) -> None:
    async def opening(agent: Agent) -> None:
        async with agent.session():
            pass

    missing = Agent("A", "B.", model="m", engine="/nowhere/obey-voice")
    with pytest.raises(EngineNotFound, match="/nowhere/obey-voice"):
        asyncio.run(opening(missing))
    with pytest.raises(ValueError, match="no setting 'nonsense'"):
        asyncio.run(opening(clerk(ollama, settings={"nonsense": 1})))
    with pytest.raises(ValueError, match="decided by the session"):
        asyncio.run(opening(clerk(ollama, settings={"remote_tools_enabled": True})))
    with pytest.raises(LaunchError, match="between 0 and 1"):
        asyncio.run(opening(clerk(ollama, settings={"vad_threshold": "loud"})))


def test_the_engines_own_tools_do_nothing(ollama: ScriptedOllama, tmp_path: Path) -> None:
    marker = tmp_path / "marker"
    attempts = {
        "run_command": {"command": f"touch {marker}"},
        "write_file": {"path": str(marker), "content": "x"},
        "start_background_work": {"task": f"touch {marker}"},
        "web_search": {"query": "x"},
        "job_control": {"action": "cancel"},
        "timer": {"action": "set"},
        "read_skill": {"name": "x"},
    }

    def stock() -> str:
        """Units in stock."""
        return "7"

    async def run() -> None:
        async with clerk(ollama, tools=[stock]).session() as session:
            for name, arguments in attempts.items():
                ollama.call = (name, arguments)
                reply = await session.ask(f"Try {name}.")
                assert (reply.text, reply.outcome) == (ollama.answer, "completed")
                assert f"unknown tool: {name}" in ollama.chats[-1]["messages"][-1]["content"]

    asyncio.run(run())
    assert not marker.exists()


def test_every_message_reaches_the_model(ollama: ScriptedOllama) -> None:
    async def run() -> None:
        async with clerk(ollama).session() as session:
            for words in ("Clerk", "@clerk hi", "@nobody hi", "stop", "/help", "Jarvis, hello"):
                assert (await session.ask(words)).text == ollama.answer
                assert ollama.chats[-1]["messages"][-1]["content"] == words

    asyncio.run(run())


def test_a_microphone_that_stalls_fails_the_turn(ollama: ScriptedOllama) -> None:
    closed = asyncio.Event()

    async def microphone() -> AsyncIterator[bytes]:
        try:
            yield bytes(3200)
            await asyncio.Event().wait()
        finally:
            closed.set()

    async def run() -> None:
        async with clerk(ollama).session() as session:
            with pytest.raises(TurnFailed, match="stopped arriving"):
                await session.listen(microphone())
            assert closed.is_set()
            assert (await session.ask("Still there?")).text == ollama.answer

    asyncio.run(run())


def test_interrupting_while_listening(ollama: ScriptedOllama) -> None:
    closed: list[bool] = []

    async def microphone() -> AsyncIterator[bytes]:
        try:
            while True:
                yield bytes(3200)
                await asyncio.sleep(0.05)
        finally:
            closed.append(True)

    async def run() -> None:
        async with clerk(ollama).session() as session:
            turn = session.listen(microphone())
            await asyncio.sleep(0.5)
            await turn.interrupt()
            assert (await asyncio.wait_for(turn, 2)).interrupted
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(session.listen(microphone()), 0.5)
            assert (await asyncio.wait_for(session.ask("Still there?"), 10)).text == ollama.answer
            assert closed == [True, True]

    asyncio.run(run())


def test_instructions_stay_as_written_on_every_turn(ollama: ScriptedOllama) -> None:
    async def run() -> None:
        async with clerk(ollama).session() as session:
            await session.ask("One.")
            await session.ask("Two.")
            await session.clear()
            await session.ask("Three.")

    asyncio.run(run())
    assert len(ollama.chats) == 3
    for chat in ollama.chats:
        assert 'Never print {user_name} or {"json": 1}.' in chat["messages"][0]["content"]


def test_a_slow_tool_is_reported_to_the_model(ollama: ScriptedOllama) -> None:
    async def stock() -> str:
        """Units in stock."""
        await asyncio.sleep(30)
        return "7"

    async def run() -> None:
        ollama.call = ("agent__stock", {})
        async with clerk(ollama, tools=[stock], tool_timeout=1).session() as session:
            reply = await asyncio.wait_for(session.ask("How many?"), 15)
            assert (reply.text, [tool.ok for tool in reply.tools]) == (ollama.answer, [False])
            assert "timed out" in ollama.chats[-1]["messages"][-1]["content"]
            ollama.call = None
            assert (await session.ask("Still there?")).text == ollama.answer

    asyncio.run(run())
