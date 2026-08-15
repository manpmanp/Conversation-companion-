import pytest

from conversation.manager import ConversationManager
from memory.database import get_connection, init_db


@pytest.fixture
def manager():
    conn = get_connection(":memory:")
    init_db(conn)
    yield ConversationManager(conn)
    conn.close()


def test_create_conversation_returns_populated_record(manager):
    conversation = manager.create_conversation("Project X")
    assert conversation.id is not None
    assert conversation.title == "Project X"
    assert conversation.created_at == conversation.updated_at


def test_create_conversation_defaults_title(manager):
    conversation = manager.create_conversation("   ")
    assert conversation.title == "New conversation"


def test_get_conversation_returns_none_when_missing(manager):
    assert manager.get_conversation(999) is None


def test_list_conversations_orders_most_recently_updated_first(manager):
    first = manager.create_conversation("first")
    second = manager.create_conversation("second")
    manager.add_message(first.id, "user", "bump first's updated_at")

    listed = manager.list_conversations()
    assert listed[0].id == first.id
    assert listed[1].id == second.id


def test_add_message_and_get_messages_round_trip(manager):
    conversation = manager.create_conversation("General")
    manager.add_message(conversation.id, "user", "Hello")
    manager.add_message(conversation.id, "assistant", "Hi there")

    messages = manager.get_messages(conversation.id)
    assert [m.role for m in messages] == ["user", "assistant"]
    assert [m.content for m in messages] == ["Hello", "Hi there"]


def test_add_message_rejects_invalid_role(manager):
    conversation = manager.create_conversation("General")
    with pytest.raises(ValueError):
        manager.add_message(conversation.id, "villain", "muahaha")


def test_add_message_rejects_empty_content(manager):
    conversation = manager.create_conversation("General")
    with pytest.raises(ValueError):
        manager.add_message(conversation.id, "user", "   ")


def test_add_message_rejects_unknown_conversation(manager):
    with pytest.raises(ValueError):
        manager.add_message(9999, "user", "hi")


def test_get_messages_respects_limit_and_order(manager):
    conversation = manager.create_conversation("General")
    for i in range(5):
        manager.add_message(conversation.id, "user", f"message {i}")

    last_two = manager.get_messages(conversation.id, limit=2)
    assert [m.content for m in last_two] == ["message 3", "message 4"]


def test_clear_conversation_removes_messages_but_keeps_conversation(manager):
    conversation = manager.create_conversation("General")
    manager.add_message(conversation.id, "user", "Hello")

    manager.clear_conversation(conversation.id)

    assert manager.get_messages(conversation.id) == []
    assert manager.get_conversation(conversation.id) is not None


def test_conversation_data_persists_across_reconnect(tmp_path):
    db_path = tmp_path / "companion.db"

    conn1 = get_connection(str(db_path))
    init_db(conn1)
    manager1 = ConversationManager(conn1)
    conversation = manager1.create_conversation("Persisted")
    manager1.add_message(conversation.id, "user", "Remember this")
    conn1.close()

    conn2 = get_connection(str(db_path))
    manager2 = ConversationManager(conn2)
    reloaded = manager2.get_conversation(conversation.id)
    messages = manager2.get_messages(conversation.id)
    conn2.close()

    assert reloaded is not None
    assert reloaded.title == "Persisted"
    assert len(messages) == 1
    assert messages[0].content == "Remember this"
