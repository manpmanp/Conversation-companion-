"""Concrete LLM providers. Provider-specific code (SDK calls, message/tool
format conversion) is isolated here; nothing else in the app imports the
`anthropic` package or knows about its request/response shapes.
"""

from __future__ import annotations

import re
import uuid

from config.settings import Settings
from llm.base import ChatMessage, LLM, LLMError, LLMResponse, ToolCall, ToolSpec


def get_llm(settings: Settings) -> LLM:
    """Factory: build the configured LLM implementation from Settings."""
    if settings.llm_provider == "mock":
        return MockLLM()
    if settings.llm_provider == "anthropic":
        return AnthropicLLM(api_key=settings.llm_api_key, model=settings.llm_model)
    raise LLMError(f"Unknown LLM provider '{settings.llm_provider}'.")


class AnthropicLLM(LLM):
    """Provider backed by the Anthropic Messages API."""

    def __init__(self, api_key: str | None, model: str) -> None:
        if not api_key:
            raise LLMError("Anthropic provider requires LLM_API_KEY to be set.")
        try:
            import anthropic
        except ImportError as exc:
            raise LLMError(
                "The 'anthropic' package is required for LLM_PROVIDER=anthropic. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def generate(
        self,
        *,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        system_prompt: str = "",
    ) -> LLMResponse:
        api_messages = [self._to_api_message(m) for m in messages]
        api_tools = (
            [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]
            if tools
            else None
        )

        try:
            kwargs: dict = {
                "model": self._model,
                "max_tokens": 1024,
                "system": system_prompt,
                "messages": api_messages,
            }
            if api_tools:
                kwargs["tools"] = api_tools
            response = self._client.messages.create(**kwargs)
        except self._anthropic.APIConnectionError as exc:
            raise LLMError(f"Could not reach the Anthropic API: {exc}") from exc
        except self._anthropic.AuthenticationError as exc:
            raise LLMError("Anthropic API rejected the configured LLM_API_KEY.") from exc
        except self._anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API returned an error (status {exc.status_code}).") from exc
        except Exception as exc:  # noqa: BLE001 - convert any SDK failure uniformly
            raise LLMError(f"Anthropic API call failed: {exc}") from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))

        content = "\n".join(text_parts).strip() or None
        return LLMResponse(content=content, tool_calls=tool_calls)

    @staticmethod
    def _to_api_message(message: ChatMessage) -> dict:
        if message.role in ("user", "system"):
            return {"role": "user", "content": message.content or ""}

        if message.role == "assistant":
            blocks: list[dict] = []
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            for call in message.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                )
            return {"role": "assistant", "content": blocks}

        if message.role == "tool":
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": message.tool_call_id,
                        "content": message.content or "",
                    }
                ],
            }

        raise LLMError(f"Cannot send message with unsupported role '{message.role}' to Anthropic.")


class MockLLM(LLM):
    """Deterministic offline provider: no network, no API key.

    Useful for trying the app, running it without credentials, and for
    exercising the tool-calling path end to end in tests/demos. It applies
    a few simple heuristics instead of real language understanding.
    """

    _GREETING_RE = re.compile(r"^\s*(hi|hello|hey)\b", re.IGNORECASE)
    _RECALL_RE = re.compile(
        r"\b(remember|recall|what do you know about me|how should you (answer|respond))\b",
        re.IGNORECASE,
    )
    _TIME_RE = re.compile(r"\b(what time|current time|what's the time)\b", re.IGNORECASE)
    _MATH_RE = re.compile(r"-?\d+(\.\d+)?\s*[+\-*/]\s*-?\d+(\.\d+)?")

    def generate(
        self,
        *,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        system_prompt: str = "",
    ) -> LLMResponse:
        last = messages[-1] if messages else None

        # Second pass of a tool round-trip: summarize the tool result in words.
        if last and last.role == "tool":
            if last.name == "current_time":
                return LLMResponse(content=f"It's currently {last.content}.")
            if last.name == "calculator":
                return LLMResponse(content=f"That comes out to {last.content}.")
            return LLMResponse(content=f"Here's what I found: {last.content}")

        user_text = (last.content or "") if last else ""
        available = {t.name for t in (tools or [])}

        if "calculator" in available and self._MATH_RE.search(user_text):
            expression = self._MATH_RE.search(user_text).group(0)
            call_id = f"mock-{uuid.uuid4().hex[:8]}"
            return LLMResponse(
                content=None,
                tool_calls=[ToolCall(id=call_id, name="calculator", arguments={"expression": expression})],
            )

        if "current_time" in available and self._TIME_RE.search(user_text):
            call_id = f"mock-{uuid.uuid4().hex[:8]}"
            return LLMResponse(
                content=None, tool_calls=[ToolCall(id=call_id, name="current_time", arguments={})]
            )

        if self._RECALL_RE.search(user_text):
            memory_lines = self._extract_memory_lines(system_prompt)
            if memory_lines:
                joined = " ".join(memory_lines)
                return LLMResponse(content=joined)
            return LLMResponse(
                content="I don't have anything remembered about that yet."
            )

        if self._GREETING_RE.search(user_text):
            return LLMResponse(content="Hello. What would you like to talk about?")

        if not user_text.strip():
            return LLMResponse(content="I didn't catch anything there — what's on your mind?")

        return LLMResponse(content="Tell me more about that.")

    @staticmethod
    def _extract_memory_lines(system_prompt: str) -> list[str]:
        lines = []
        in_section = False
        for line in system_prompt.splitlines():
            if line.strip().lower().startswith("relevant memories"):
                in_section = True
                continue
            if in_section:
                stripped = line.strip()
                if stripped.startswith("- "):
                    lines.append(stripped[2:].rstrip(".") + ".")
                elif stripped:
                    break
        return lines
