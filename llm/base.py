"""Provider-agnostic interface between the agent and a language model.

Nothing outside the `llm` package should know which AI provider is in use.
Callers build a list of ChatMessage + ToolSpec and get back an LLMResponse;
provider.py maps that onto whichever SDK is configured.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class LLMError(Exception):
    """Raised when a provider call fails (network, API, or auth error).

    Provider implementations must catch their SDK-specific exceptions and
    re-raise as LLMError with a message that never includes secrets.
    """


@dataclass(frozen=True)
class ToolCall:
    """A request from the model to invoke one of the tools it was offered."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatMessage:
    """One turn of conversation passed to the LLM.

    - role="user" / "system": `content` is the text.
    - role="assistant": `content` is the text reply (may be None if the
      model only made tool calls), `tool_calls` holds any tool requests.
    - role="tool": `content` is the tool's result text, `tool_call_id` and
      `name` identify which call it answers.
    """

    role: str
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    """JSON-schema description of a tool, as offered to the model."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM(ABC):
    """Abstract interface every provider implements."""

    @abstractmethod
    def generate(
        self,
        *,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        system_prompt: str = "",
    ) -> LLMResponse:
        """Generate the next assistant turn given conversation `messages`."""
        raise NotImplementedError
