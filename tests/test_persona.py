import pytest

from memory.database import get_connection, init_db
from memory.persona_manager import DEFAULT_PERSONA_NAME, PersonaManager


@pytest.fixture
def manager():
    conn = get_connection(":memory:")
    init_db(conn)
    yield PersonaManager(conn)
    conn.close()


def test_default_persona_is_seeded_and_active(manager):
    active = manager.get_active_persona()
    assert active.name == DEFAULT_PERSONA_NAME
    assert active.is_active is True


def test_create_persona_does_not_activate_by_default(manager):
    persona = manager.create_persona("Nova", "An upbeat sci-fi nerd.")
    assert persona.is_active is False
    assert manager.get_active_persona().name == DEFAULT_PERSONA_NAME


def test_create_persona_with_activate_switches_active(manager):
    persona = manager.create_persona("Nova", "An upbeat sci-fi nerd.", activate=True)
    assert persona.is_active is True
    assert manager.get_active_persona().id == persona.id


def test_create_persona_rejects_duplicate_name_case_insensitive(manager):
    manager.create_persona("Nova", "An upbeat sci-fi nerd.")
    with pytest.raises(ValueError):
        manager.create_persona("nova", "Something else.")


def test_create_persona_rejects_empty_fields(manager):
    with pytest.raises(ValueError):
        manager.create_persona("   ", "description")
    with pytest.raises(ValueError):
        manager.create_persona("Name", "   ")


def test_get_persona_by_name_is_case_insensitive(manager):
    manager.create_persona("Nova", "An upbeat sci-fi nerd.")
    assert manager.get_persona_by_name("NOVA") is not None


def test_list_personas_includes_default_and_new(manager):
    manager.create_persona("Nova", "An upbeat sci-fi nerd.")
    names = {p.name for p in manager.list_personas()}
    assert names == {DEFAULT_PERSONA_NAME, "Nova"}


def test_set_active_persona_switches_and_deactivates_others(manager):
    nova = manager.create_persona("Nova", "An upbeat sci-fi nerd.")
    manager.set_active_persona(nova.id)

    active = manager.get_active_persona()
    assert active.id == nova.id
    others = [p for p in manager.list_personas() if p.id != nova.id]
    assert all(not p.is_active for p in others)


def test_set_active_persona_rejects_unknown_id(manager):
    with pytest.raises(ValueError):
        manager.set_active_persona(999)


def test_update_persona_changes_description(manager):
    nova = manager.create_persona("Nova", "An upbeat sci-fi nerd.")
    updated = manager.update_persona(nova.id, description="A grumpy but lovable robot.")
    assert updated.description == "A grumpy but lovable robot."
    assert updated.name == "Nova"


def test_delete_persona_removes_inactive_persona(manager):
    nova = manager.create_persona("Nova", "An upbeat sci-fi nerd.")
    assert manager.delete_persona(nova.id) is True
    assert manager.get_persona(nova.id) is None


def test_delete_persona_refuses_to_delete_active(manager):
    active = manager.get_active_persona()
    with pytest.raises(ValueError):
        manager.delete_persona(active.id)


def test_delete_persona_refuses_to_delete_last_remaining(manager):
    active = manager.get_active_persona()
    nova = manager.create_persona("Nova", "An upbeat sci-fi nerd.", activate=True)
    manager.delete_persona(active.id)
    with pytest.raises(ValueError):
        manager.delete_persona(nova.id)


def test_persona_persists_across_reconnect(tmp_path):
    db_path = tmp_path / "companion.db"

    conn1 = get_connection(str(db_path))
    init_db(conn1)
    manager1 = PersonaManager(conn1)
    manager1.create_persona("Nova", "An upbeat sci-fi nerd.", activate=True)
    conn1.close()

    conn2 = get_connection(str(db_path))
    manager2 = PersonaManager(conn2)
    active = manager2.get_active_persona()
    conn2.close()

    assert active.name == "Nova"
