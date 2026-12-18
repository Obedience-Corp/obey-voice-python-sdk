import asyncio
import enum
from typing import Annotated, Any, Literal

import pytest

from obey_voice import ToolError, tool
from obey_voice.tools import as_tool


class Size(enum.Enum):
    SMALL = "small"
    LARGE = "large"


def order(
    item: Annotated[str, "What to order"],
    count: int,
    size: Size = Size.SMALL,
    extras: list[str] | None = None,
    when: Literal["now", "later"] = "now",
) -> dict[str, Any]:
    """Order something."""
    return {"item": item, "count": count, "size": size.name, "extras": extras, "when": when}


def call(function: Any, **arguments: Any) -> str:
    return asyncio.run(as_tool(function).call(arguments))


def test_schema_comes_from_the_signature() -> None:
    described = as_tool(order)
    assert (described.name, described.description) == ("order", "Order something.")
    assert described.parameters == {
        "type": "object",
        "properties": {
            "item": {"type": "string", "description": "What to order"},
            "count": {"type": "integer"},
            "size": {"type": "string", "enum": ["small", "large"]},
            "extras": {"type": "array", "items": {"type": "string"}},
            "when": {"type": "string", "enum": ["now", "later"]},
        },
        "required": ["item", "count"],
    }


def test_arguments_reach_the_function_as_their_hinted_types() -> None:
    said = call(order, item="tea", count="2", size="large", extras=["milk"])
    expected = '{"item": "tea", "count": 2, "size": "LARGE", "extras": ["milk"], "when": "now"}'
    assert said == expected


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"item": "tea"}, "'count' is required"),
        ({"item": "tea", "count": 1.5}, "'count' must be of type integer"),
        ({"item": "tea", "count": True}, "'count' must be of type integer"),
        ({"item": "tea", "count": 1, "size": "huge"}, "must be one of"),
        ({"item": "tea", "count": 1, "extras": "milk"}, "'extras' must be of type array"),
        ({"item": "tea", "count": 1, "shell": "rm"}, "unknown argument: shell"),
    ],
)
def test_bad_arguments_never_reach_the_function(arguments: dict[str, Any], reason: str) -> None:
    with pytest.raises(ToolError, match=reason):
        call(order, **arguments)


def test_async_functions_and_their_results() -> None:
    async def nothing() -> None:
        """Do nothing."""

    async def words() -> str:
        """Say words."""
        return "some words"

    assert call(nothing) == "done"
    assert call(words) == "some words"


def test_decorator_renames_without_changing_the_function() -> None:
    @tool(name="add_two", description="Add two numbers.")
    def add(a: int, b: int) -> int:
        return a + b

    assert add(1, 2) == 3
    assert (as_tool(add).name, as_tool(add).description) == ("add_two", "Add two numbers.")


def test_functions_the_model_could_not_use_are_refused() -> None:
    def silent(a: int) -> None:
        pass

    def untyped(a) -> None:  # type: ignore[no-untyped-def]
        """Untyped."""

    def mixed(a: int | str) -> None:
        """Mixed."""

    def spread(*a: int) -> None:
        """Spread."""

    with pytest.raises(ValueError, match="needs a docstring"):
        as_tool(silent)
    for function, reason in ((untyped, "type hint"), (mixed, "union"), (spread, "keyword")):
        with pytest.raises(TypeError, match=reason):
            as_tool(function)
    with pytest.raises(ValueError, match="lower-case"):
        as_tool(lambda: None)
