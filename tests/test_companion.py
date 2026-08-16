import pytest

from agent.companion import Companion
from agent.tools import build_default_registry
from conversation.manager import ConversationManager
from llm.base import LLM, LLMError, LLMResponse, ToolCall
from llm.provider import MockLLM
from memory.database import get_connection, init_db
from memory.memory_manager import MemoryManager
from memory.persona_manager import PersonaManager


class ScriptedLLM(LLM):
    """Test double: returns pre-programmed responses in sequence, and never
    makes a real network call."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def generate(self, *, messages, tools=None, system_prompt=""):
        self.calls.append((list(messages), tools, system_prompt))
        return self._responses.pop(0)


class FailingLLM(LLM):
    def generate(self, *, messages, tools=None, system_prompt=""):
        raise LLMError("simulated network failure")


@pytest.fixture
def wired():
    conn = get_connection(":memory:")
    init_db(conn)
    conversations = ConversationManager(conn)
    memories = MemoryManager(conn)
    conversation = conversations.create_conversation("Test")
    yield conversations, memories, conversation
    conn.close()


def test_respond_persists_user_and_assistant_messages(wired):
    conversations, memories, conversation = wired
    llm = ScriptedLLM([LLMResponse(content="Hello there.")])
    companion = Companion(llm, conversations, memories)

    reply = companion.respond(conversation.id, "Hi")

    assert reply == "Hello there."
    messages = conversations.get_messages(conversation.id)
    assert [m.role for m in messages] == ["user", "assistant"]


def test_respond_rejects_empty_message(wired):
    conversations, memories, conversation = wired
    companion = Companion(ScriptedLLM([]), conversations, memories)
    with pytest.raises(ValueError):
        companion.respond(conversation.id, "   ")


def test_explicit_remember_request_is_stored_as_memory(wired):
    conversations, memories, conversation = wired
    llm = ScriptedLLM([LLMResponse(content="Got it.")])
    companion = Companion(llm, conversations, memories)

    companion.respond(conversation.id, "Remember that I prefer concise answers.")

    stored = memories.list_memories()
    assert len(stored) == 1
    assert stored[0].content == "I prefer concise answers"
    assert stored[0].category == "explicit"


def test_relevant_memories_are_passed_to_the_llm(wired):
    conversations, memories, conversation = wired
    memories.save_memory("User prefers concise answers.", category="explicit")
    llm = ScriptedLLM([LLMResponse(content="Sure.")])
    companion = Companion(llm, conversations, memories)

    companion.respond(conversation.id, "How should you answer me?")

    _, _, system_prompt = llm.calls[0]
    assert "User prefers concise answers." in system_prompt


def test_tool_call_is_executed_and_result_fed_back_to_llm(wired):
    conversations, memories, conversation = wired
    llm = ScriptedLLM(
        [
            LLMResponse(
                content=None,
                tool_calls=[ToolCall(id="call-1", name="calculator", arguments={"expression": "2 + 2"})],
            ),
            LLMResponse(content="That's 4."),
        ]
    )
    companion = Companion(llm, conversations, memories, tools=build_default_registry())

    reply = companion.respond(conversation.id, "What is 2 + 2?")

    assert reply == "That's 4."
    assert len(llm.calls) == 2
    tool_messages = [m for m in conversations.get_messages(conversation.id) if m.role == "tool"]
    assert len(tool_messages) == 1
    assert "calculator" in tool_messages[0].content


def test_unknown_tool_call_returns_error_without_crashing(wired):
    conversations, memories, conversation = wired
    llm = ScriptedLLM(
        [
            LLMResponse(
                content=None,
                tool_calls=[ToolCall(id="call-1", name="does_not_exist", arguments={})],
            ),
            LLMResponse(content="Sorry about that."),
        ]
    )
    companion = Companion(llm, conversations, memories, tools=build_default_registry())

    reply = companion.respond(conversation.id, "Do the impossible thing.")

    assert reply == "Sorry about that."


def test_llm_failure_propagates_as_llm_error(wired):
    conversations, memories, conversation = wired
    companion = Companion(FailingLLM(), conversations, memories)
    with pytest.raises(LLMError):
        companion.respond(conversation.id, "Hello")

    # The user's message is still persisted even though the reply failed.
    messages = conversations.get_messages(conversation.id)
    assert [m.role for m in messages] == ["user"]


def test_mock_llm_end_to_end_conversation_and_memory_recall(wired):
    conversations, memories, conversation = wired
    companion = Companion(MockLLM(), conversations, memories, tools=build_default_registry())

    greeting = companion.respond(conversation.id, "Hello")
    assert "talk about" in greeting.lower()

    companion.respond(conversation.id, "Remember that I prefer concise answers.")

    recall = companion.respond(conversation.id, "How should you answer me?")
    assert "concise" in recall.lower()


@pytest.fixture
def wired_with_personas():
    conn = get_connection(":memory:")
    init_db(conn)
    conversations = ConversationManager(conn)
    memories = MemoryManager(conn)
    personas = PersonaManager(conn)
    conversation = conversations.create_conversation("Test")
    yield conversations, memories, personas, conversation
    conn.close()


def test_active_persona_name_appears_in_system_prompt(wired_with_personas):
    conversations, memories, personas, conversation = wired_with_personas
    llm = ScriptedLLM([LLMResponse(content="Hi.")])
    companion = Companion(llm, conversations, memories, personas=personas)

    companion.respond(conversation.id, "Hello")

    _, _, system_prompt = llm.calls[0]
    assert "You are currently the persona 'Default'." in system_prompt


def test_switch_persona_tool_changes_persona_within_same_turn(wired_with_personas):
    conversations, memories, personas, conversation = wired_with_personas
    personas.create_persona("Nova", "An upbeat sci-fi nerd.")
    llm = ScriptedLLM(
        [
            LLMResponse(
                content=None,
                tool_calls=[ToolCall(id="call-1", name="switch_persona", arguments={"name": "Nova"})],
            ),
            LLMResponse(content="I'm Nova now."),
        ]
    )
    companion = Companion(llm, conversations, memories, personas=personas)

    reply = companion.respond(conversation.id, "Can you be Nova instead?")

    assert reply == "I'm Nova now."
    assert personas.get_active_persona().name == "Nova"
    _, _, second_system_prompt = llm.calls[1]
    assert "You are currently the persona 'Nova'." in second_system_prompt


def test_create_persona_tool_creates_and_activates_new_persona(wired_with_personas):
    conversations, memories, personas, conversation = wired_with_personas
    llm = ScriptedLLM(
        [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="create_persona",
                        arguments={"name": "Jack", "description": "A witty pirate."},
                    )
                ],
            ),
            LLMResponse(content="Arr, I'm Jack now."),
        ]
    )
    companion = Companion(llm, conversations, memories, personas=personas)

    reply = companion.respond(conversation.id, "Make up a pirate persona named Jack.")

    assert reply == "Arr, I'm Jack now."
    active = personas.get_active_persona()
    assert active.name == "Jack"
    assert active.description == "A witty pirate."


def test_mock_llm_invokes_calculator_tool(wired):
    conversations, memories, conversation = wired
    companion = Companion(MockLLM(), conversations, memories, tools=build_default_registry())

    reply = companion.respond(conversation.id, "What is 12 * 4?")

    assert "48" in reply
    tool_messages = [m for m in conversations.get_messages(conversation.id) if m.role == "tool"]
    assert len(tool_messages) == 1
