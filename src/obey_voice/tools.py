"""Python functions as tools the model can call."""

from __future__ import annotations

import asyncio
import enum
import inspect
import json
import re
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar, overload

from .errors import ToolError

_NAME = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_SCALARS: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}

F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class Tool:
    """A function offered to the model, with the schema of its arguments."""

    name: str
    description: str
    parameters: dict[str, Any]
    function: Callable[..., Any] = field(repr=False)
    annotations: dict[str, Any] = field(repr=False)

    async def call(self, arguments: dict[str, Any]) -> str:
        """Check the arguments, run the function and return the text the model reads."""
        unknown = arguments.keys() - self.annotations.keys()
        if unknown:
            raise ToolError(f"unknown argument: {', '.join(sorted(unknown))}")
        for name in self.parameters["required"]:
            if name not in arguments:
                raise ToolError(f"argument {name!r} is required")
        values = {
            name: _convert(value, self.annotations[name], name) for name, value in arguments.items()
        }
        if inspect.iscoroutinefunction(self.function):
            result = await self.function(**values)
        else:
            result = await asyncio.to_thread(self.function, **values)
            if inspect.isawaitable(result):
                result = await result
        if isinstance(result, str):
            return result
        if result is None:
            return "done"
        return json.dumps(result, ensure_ascii=False, default=str)


@overload
def tool(function: F, /) -> F: ...
@overload
def tool(*, name: str | None = None, description: str | None = None) -> Callable[[F], F]: ...
def tool(
    function: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """Set a tool's name or description where the function's own do not suit.

    The decorated function is unchanged, so it can still be called and tested
    directly. A plain function needs no decorator.
    """

    def mark(target: F) -> F:
        target.__obey_voice_tool__ = (name, description)  # type: ignore[attr-defined]
        return target

    return mark if function is None else mark(function)


def as_tool(function: Callable[..., Any] | Tool) -> Tool:
    """Describe a function to the model from its name, docstring and type hints."""
    if isinstance(function, Tool):
        return function
    given_name, given_description = getattr(function, "__obey_voice_tool__", (None, None))
    name = str(given_name or getattr(function, "__name__", ""))
    if not _NAME.match(name):
        raise ValueError(
            f"tool name {name!r} must be lower-case letters, digits and underscores, "
            "start with a letter and be at most 41 characters"
        )
    description = given_description or inspect.getdoc(function)
    if not description:
        raise ValueError(f"tool {name!r} needs a docstring: the model reads it to decide when to")
    hints = typing.get_type_hints(function, include_extras=True)
    properties: dict[str, Any] = {}
    required: list[str] = []
    annotations: dict[str, Any] = {}
    for parameter in inspect.signature(function).parameters.values():
        if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
            raise TypeError(f"tool {name!r}: argument {parameter.name!r} must accept a keyword")
        if parameter.name not in hints:
            raise TypeError(f"tool {name!r}: argument {parameter.name!r} needs a type hint")
        annotations[parameter.name] = hints[parameter.name]
        try:
            properties[parameter.name] = _schema(hints[parameter.name])
        except TypeError as error:
            raise TypeError(f"tool {name!r}: argument {parameter.name!r}: {error}") from None
        if parameter.default is parameter.empty:
            required.append(parameter.name)
    return Tool(
        name=name,
        description=description,
        parameters={"type": "object", "properties": properties, "required": required},
        function=function,
        annotations=annotations,
    )


def _optional(annotation: Any) -> Any | None:
    """The X of X | None, or None for anything else."""
    if typing.get_origin(annotation) not in (typing.Union, types.UnionType):
        return None
    members = [member for member in typing.get_args(annotation) if member is not type(None)]
    if len(members) == 1 and len(typing.get_args(annotation)) == 2:
        return members[0]
    raise TypeError("a union is only supported with None")


def _schema(annotation: Any) -> dict[str, Any]:
    if typing.get_origin(annotation) is typing.Annotated:
        inner, *notes = typing.get_args(annotation)
        text = next((note for note in notes if isinstance(note, str)), None)
        return _schema(inner) | ({"description": text} if text else {})
    if inner := _optional(annotation):
        return _schema(inner)
    if annotation in _SCALARS:
        return {"type": _SCALARS[annotation]}
    origin = typing.get_origin(annotation) or annotation
    if origin is Literal:
        choices = list(typing.get_args(annotation))
        kinds = {_SCALARS.get(type(choice)) for choice in choices}
        if len(kinds) == 1 and None not in kinds:
            return {"type": kinds.pop(), "enum": choices}
    elif isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return _schema(Literal[tuple(member.value for member in annotation)])
    elif origin is list:
        members = typing.get_args(annotation)
        return {"type": "array", "items": _schema(members[0]) if members else {}}
    elif origin is dict:
        return {"type": "object"}
    raise TypeError(
        f"{annotation!r} is not supported; "
        "use str, int, float, bool, list, dict, Literal or an Enum"
    )


def _convert(value: Any, annotation: Any, name: str) -> Any:
    """The model's value as the hinted type. Small models send "3" for 3."""
    if typing.get_origin(annotation) is typing.Annotated:
        return _convert(value, typing.get_args(annotation)[0], name)
    if inner := _optional(annotation):
        return None if value is None else _convert(value, inner, name)
    origin = typing.get_origin(annotation) or annotation
    if origin is Literal:
        for choice in typing.get_args(annotation):
            if type(choice) is type(value) and choice == value:
                return choice
            if not isinstance(choice, str) and str(choice).lower() == str(value).lower():
                return choice
    elif isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        for member in annotation:
            if member.value == value or str(member.value) == str(value):
                return member
    elif annotation is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
    elif annotation in (int, float) and not isinstance(value, bool):
        try:
            number = float(value)
            if annotation is float:
                return number
            if number.is_integer():
                return int(number)
        except (TypeError, ValueError, OverflowError):
            pass
    elif annotation is str:
        if isinstance(value, str):
            return value
        if isinstance(value, int | float):
            return str(value)
    elif origin is list and isinstance(value, list):
        members = typing.get_args(annotation)
        return [_convert(item, members[0], name) for item in value] if members else value
    elif origin is dict and isinstance(value, dict):
        return value
    schema = _schema(annotation)
    wanted = f"one of {schema['enum']}" if "enum" in schema else f"of type {schema['type']}"
    raise ToolError(f"argument {name!r} must be {wanted}")
