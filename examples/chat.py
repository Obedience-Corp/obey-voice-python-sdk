"""Type to an agent that can use two Python functions.

    uv run python examples/chat.py MODEL

MODEL is an Ollama model that supports tool calls.
"""

import asyncio
import sys

from obey_voice import Agent, TextDelta, ToolError, ToolStarted

STOCK = {"oat milk": 4, "espresso beans": 0}


def check_stock(item: str) -> str:
    """Look up how many of an item are in stock. Use it before promising anything."""
    for name, count in STOCK.items():
        if item.lower() in name or name in item.lower():
            return f"{count} of {name}"
    raise ToolError(f"we do not sell {item!r}; we sell {', '.join(STOCK)}")


def reorder(item: str, count: int) -> str:
    """Order more of an item from the supplier."""
    STOCK[item] = STOCK.get(item, 0) + count
    return f"ordered {count} of {item}"


async def main(model: str) -> None:
    agent = Agent(
        "Robin",
        "You run the stock room of a small cafe. Be brief and concrete.",
        model=model,
        tools=[check_stock, reorder],
    )
    async with agent.session() as session:
        while text := (await asyncio.to_thread(input, "you> ")).strip():
            turn = session.ask(text)
            async for event in turn:
                match event:
                    case ToolStarted(name=name):
                        print(f"[{name}]", end=" ", flush=True)
                    case TextDelta(text=piece):
                        print(piece, end="", flush=True)
            print()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
