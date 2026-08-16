import pytest

from memory.database import get_connection, init_db
from memory.memory_manager import MemoryManager


@pytest.fixture
def manager():
    conn = get_connection(":memory:")
    init_db(conn)
    yield MemoryManager(conn)
    conn.close()


def test_save_and_get_memory(manager):
    memory = manager.save_memory("User prefers concise answers.", category="explicit")
    fetched = manager.get_memory(memory.id)
    assert fetched is not None
    assert fetched.content == "User prefers concise answers."
    assert fetched.category == "explicit"


def test_save_memory_is_idempotent_for_identical_content(manager):
    first = manager.save_memory("User loves hiking.", category="explicit")
    second = manager.save_memory("User loves hiking.", category="explicit")
    assert first.id == second.id
    assert len(manager.list_memories()) == 1


def test_save_memory_rejects_empty_content(manager):
    with pytest.raises(ValueError):
        manager.save_memory("   ")


def test_get_memory_returns_none_when_missing(manager):
    assert manager.get_memory(999) is None


def test_list_memories_orders_most_recently_updated_first(manager):
    first = manager.save_memory("first fact")
    second = manager.save_memory("second fact")
    manager.update_memory(first.id, content="first fact, revised")

    listed = manager.list_memories()
    assert listed[0].id == first.id
    assert listed[1].id == second.id


def test_list_memories_filters_by_category(manager):
    manager.save_memory("explicit fact", category="explicit")
    manager.save_memory("general fact", category="general")

    explicit_only = manager.list_memories(category="explicit")
    assert len(explicit_only) == 1
    assert explicit_only[0].content == "explicit fact"


def test_search_memories_finds_keyword_overlap(manager):
    manager.save_memory("User prefers concise technical explanations.")
    manager.save_memory("User is working on a hardware project.")
    manager.save_memory("User likes hiking on weekends.")

    results = manager.search_memories("Can you keep your explanations concise?")

    assert any("concise" in r.content for r in results)
    assert all("hiking" not in r.content for r in results)


def test_search_memories_returns_empty_when_nothing_relevant(manager):
    manager.save_memory("User is working on a hardware project.")
    assert manager.search_memories("what's the weather like") == []


def test_search_memories_respects_limit(manager):
    for i in range(10):
        manager.save_memory(f"fact number {i} about programming")

    results = manager.search_memories("tell me about programming", limit=3)
    assert len(results) == 3


def test_update_memory_changes_content_and_category(manager):
    memory = manager.save_memory("old content", category="general")
    updated = manager.update_memory(memory.id, content="new content", category="explicit")
    assert updated.content == "new content"
    assert updated.category == "explicit"
    assert updated.updated_at >= memory.updated_at


def test_update_memory_missing_id_raises(manager):
    with pytest.raises(ValueError):
        manager.update_memory(999, content="x")


def test_delete_memory_removes_it(manager):
    memory = manager.save_memory("to be deleted")
    assert manager.delete_memory(memory.id) is True
    assert manager.get_memory(memory.id) is None


def test_delete_memory_returns_false_when_missing(manager):
    assert manager.delete_memory(999) is False


def test_memory_persists_across_reconnect(tmp_path):
    db_path = tmp_path / "companion.db"

    conn1 = get_connection(str(db_path))
    init_db(conn1)
    manager1 = MemoryManager(conn1)
    manager1.save_memory("User prefers concise answers.", category="explicit")
    conn1.close()

    conn2 = get_connection(str(db_path))
    manager2 = MemoryManager(conn2)
    memories = manager2.list_memories()
    conn2.close()

    assert len(memories) == 1
    assert memories[0].content == "User prefers concise answers."
