"""Tool-calling architecture for the agent.

A Tool pairs a provider-agnostic schema (ToolSpec, offered to the LLM) with
a local Python handler (executed by us, never by the model). Adding a new
tool later means writing a handler + spec and registering it - nothing
else in the app needs to change.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from llm.base import ToolSpec

_ALLOWED_EXPRESSION_CHARS = set("0123456789+-*/(). \t")


class ToolError(Exception):
    """Raised when a tool is unknown, given bad arguments, or fails to run."""


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    handler: Callable[[dict[str, Any]], str]


class ToolRegistry:
    """Holds the set of tools available to the agent this run."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.spec.name] = tool

    def specs(self) -> list[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    def invoke(self, name: str, arguments: dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"Unknown tool '{name}'.")
        try:
            return tool.handler(arguments)
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface any handler failure uniformly
            raise ToolError(f"Tool '{name}' failed: {exc}") from exc


def _current_time_handler(arguments: dict[str, Any]) -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z").strip()


def _calculator_handler(arguments: dict[str, Any]) -> str:
    expression = arguments.get("expression")
    if not expression or not isinstance(expression, str):
        raise ToolError("calculator requires a string 'expression' argument.")
    if not set(expression) <= _ALLOWED_EXPRESSION_CHARS:
        raise ToolError(
            "calculator only supports digits and + - * / ( ) . characters."
        )
    try:
        # Safe: the character whitelist above rules out names, attributes,
        # and statements, so only arithmetic on literals can be evaluated.
        result = eval(expression, {"__builtins__": {}}, {})
    except Exception as exc:
        raise ToolError(f"Could not evaluate '{expression}': {exc}") from exc
    return str(result)


def build_default_registry() -> ToolRegistry:
    """The tools shipped in v0.1: current_time and calculator."""
    registry = ToolRegistry()

    registry.register(
        Tool(
            spec=ToolSpec(
                name="current_time",
                description="Get the current local date and time.",
                parameters={"type": "object", "properties": {}, "required": []},
            ),
            handler=_current_time_handler,
        )
    )

    registry.register(
        Tool(
            spec=ToolSpec(
                name="calculator",
                description=(
                    "Evaluate a simple arithmetic expression, e.g. '12 * (4 + 1)'."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Arithmetic expression using + - * / ( ).",
                        }
                    },
                    "required": ["expression"],
                },
            ),
            handler=_calculator_handler,
        )
    )

    return registry
