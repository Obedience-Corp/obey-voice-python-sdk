"""Answer with your own Python function in place of a model, and save the speech.

uv run python examples/own_model.py
"""

from collections.abc import AsyncIterator

from obey_voice import Agent, Message


async def respond(messages: list[Message]) -> AsyncIterator[str]:
    """Call any model here. Text is spoken sentence by sentence as you yield it."""
    asked = [message.content for message in messages if message.role == "user"]
    yield f"That was question number {len(asked)}. "
    yield f"You asked: {asked[-1]}"


agent = Agent("Counter", "You count questions.", respond=respond)

if __name__ == "__main__":
    with agent.sync_session() as session:
        for question in ("What time is it?", "And now?"):
            reply = session.ask(question)
            print(reply.text)
        if reply.audio is not None:
            reply.audio.save_wav("reply.wav")
            print(f"saved reply.wav ({reply.audio.seconds:.1f} s)")
