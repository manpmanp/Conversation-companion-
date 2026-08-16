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
from memory.persona_manager import PersonaManager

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


def build_persona_tools(personas: PersonaManager) -> list[Tool]:
    """Tools that let the model manage personas as part of conversation -
    e.g. the user says "be a sarcastic pirate named Jack" and the model
    calls create_persona instead of just play-acting it in text.
    """

    def _list_personas(arguments: dict[str, Any]) -> str:
        all_personas = personas.list_personas()
        if not all_personas:
            return "No personas exist yet."
        return "; ".join(
            f"{p.name}{' (active)' if p.is_active else ''}: {p.description}" for p in all_personas
        )

    def _switch_persona(arguments: dict[str, Any]) -> str:
        name = arguments.get("name")
        if not name or not isinstance(name, str):
            raise ToolError("switch_persona requires a string 'name' argument.")
        persona = personas.get_persona_by_name(name)
        if persona is None:
            raise ToolError(f"No persona named '{name}'. Use list_personas to see available ones.")
        personas.set_active_persona(persona.id)
        return f"Switched to persona '{persona.name}'."

    def _create_persona(arguments: dict[str, Any]) -> str:
        name = arguments.get("name")
        description = arguments.get("description")
        if not name or not isinstance(name, str):
            raise ToolError("create_persona requires a string 'name' argument.")
        if not description or not isinstance(description, str):
            raise ToolError("create_persona requires a string 'description' argument.")
        try:
            persona = personas.create_persona(name, description, activate=True)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        return f"Created and switched to new persona '{persona.name}'."

    return [
        Tool(
            spec=ToolSpec(
                name="list_personas",
                description="List every persona/character available, and which one is active.",
                parameters={"type": "object", "properties": {}, "required": []},
            ),
            handler=_list_personas,
        ),
        Tool(
            spec=ToolSpec(
                name="switch_persona",
                description="Switch the active persona/character to an existing one by name.",
                parameters={
                    "type": "object",
                    "properties": {"name": {"type": "string", "description": "Existing persona's name."}},
                    "required": ["name"],
                },
            ),
            handler=_switch_persona,
        ),
        Tool(
            spec=ToolSpec(
                name="create_persona",
                description=(
                    "Create a brand new persona/character with a name and a description of "
                    "how it talks and behaves, then switch to it."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Persona's name."},
                        "description": {
                            "type": "string",
                            "description": "How this persona should talk, act, and what it's like.",
                        },
                    },
                    "required": ["name", "description"],
                },
            ),
            handler=_create_persona,
        ),
    ]
