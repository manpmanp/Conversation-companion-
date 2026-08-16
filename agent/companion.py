"""The agent: wires the LLM, memory, tools, personas, and personality
together to turn one user message into one companion reply.
"""

from __future__ import annotations

import re

from agent.personality import build_system_prompt
from agent.tools import ToolError, ToolRegistry, build_default_registry, build_persona_tools
from conversation.manager import ConversationManager
from llm.base import ChatMessage, LLM, ToolCall
from memory.memory_manager import MemoryManager
from memory.persona_manager import PersonaManager

# "remember [that] <fact>" (case-insensitive, optional leading "please")
_REMEMBER_RE = re.compile(r"^\s*(?:please\s+)?remember\s+(?:that\s+)?(.+)$", re.IGNORECASE)

MAX_HISTORY_MESSAGES = 20
MAX_TOOL_ROUNDS = 3
MAX_RELEVANT_MEMORIES = 5


class Companion:
    """The single agent in v0.1. One LLM, one tool set, a swappable persona."""

    def __init__(
        self,
        llm: LLM,
        conversations: ConversationManager,
        memories: MemoryManager,
        personas: PersonaManager | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        self._llm = llm
        self._conversations = conversations
        self._memories = memories
        self._personas = personas
        self._tools = tools or build_default_registry()
        if personas is not None:
            for tool in build_persona_tools(personas):
                self._tools.register(tool)

    def respond(self, conversation_id: int, user_text: str) -> str:
        """Handle one user message: persist it, update memory, ask the LLM
        (looping through any tool calls, including persona switches),
        persist and return the reply.
        """
        user_text = user_text.strip()
        if not user_text:
            raise ValueError("Message must not be empty.")

        self._conversations.add_message(conversation_id, "user", user_text)

        explicit_fact = self._extract_explicit_memory(user_text)
        if explicit_fact:
            self._memories.save_memory(explicit_fact, category="explicit")

        relevant = self._memories.search_memories(user_text, limit=MAX_RELEVANT_MEMORIES)
        memory_contents = [m.content for m in relevant]

        history = self._conversations.get_messages(conversation_id, limit=MAX_HISTORY_MESSAGES)
        chat_messages = [
            ChatMessage(role=m.role, content=m.content)
            for m in history
            if m.role in ("user", "assistant")
        ]

        reply_text = self._run_with_tools(conversation_id, chat_messages, memory_contents)

        self._conversations.add_message(conversation_id, "assistant", reply_text)
        return reply_text

    def _build_system_prompt(self, memory_contents: list[str]) -> str:
        persona = self._personas.get_active_persona() if self._personas else None
        return build_system_prompt(
            relevant_memories=memory_contents,
            persona_name=persona.name if persona else None,
            persona_description=persona.description if persona else None,
        )

    def _run_with_tools(
        self, conversation_id: int, chat_messages: list[ChatMessage], memory_contents: list[str]
    ) -> str:
        tool_specs = self._tools.specs()
        working_messages = list(chat_messages)

        for _ in range(MAX_TOOL_ROUNDS):
            # Rebuilt every round so a persona switch takes effect immediately
            # within the same turn, not just on the next message.
            system_prompt = self._build_system_prompt(memory_contents)
            response = self._llm.generate(
                messages=working_messages, tools=tool_specs, system_prompt=system_prompt
            )
            if not response.tool_calls:
                return response.content or "..."

            working_messages.append(
                ChatMessage(role="assistant", content=response.content, tool_calls=response.tool_calls)
            )
            for call in response.tool_calls:
                result = self._invoke_tool(call)
                working_messages.append(
                    ChatMessage(role="tool", content=result, tool_call_id=call.id, name=call.name)
                )
                self._conversations.add_message(
                    conversation_id, "tool", f"{call.name}({call.arguments}) -> {result}"
                )

        # Ran out of tool rounds; force a final answer without further tool use.
        final_system_prompt = self._build_system_prompt(memory_contents)
        final = self._llm.generate(messages=working_messages, tools=None, system_prompt=final_system_prompt)
        return final.content or "..."

    def _invoke_tool(self, call: ToolCall) -> str:
        try:
            return self._tools.invoke(call.name, call.arguments)
        except ToolError as exc:
            return f"Error: {exc}"

    @staticmethod
    def _extract_explicit_memory(user_text: str) -> str | None:
        match = _REMEMBER_RE.match(user_text)
        if not match:
            return None
        fact = match.group(1).strip().rstrip(".")
        return fact or None
