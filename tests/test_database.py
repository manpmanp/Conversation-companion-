import sqlite3

from memory.database import get_connection, init_db


def test_init_db_creates_expected_tables(tmp_path):
    db_path = tmp_path / "companion.db"
    conn = get_connection(str(db_path))
    init_db(conn)

    tables = {
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
    assert {"conversations", "messages", "memories"} <= tables
    conn.close()


def test_init_db_is_idempotent(tmp_path):
    db_path = tmp_path / "companion.db"
    conn = get_connection(str(db_path))
    init_db(conn)
    init_db(conn)  # must not raise on second call
    conn.close()


def test_get_connection_creates_parent_directory(tmp_path):
    nested_path = tmp_path / "nested" / "dir" / "companion.db"
    conn = get_connection(str(nested_path))
    assert nested_path.parent.exists()
    conn.close()


def test_row_factory_allows_column_access_by_name(tmp_path):
    db_path = tmp_path / "companion.db"
    conn = get_connection(str(db_path))
    init_db(conn)
    conn.execute(
        "INSERT INTO conversations (title, created_at, updated_at) VALUES ('t', 'now', 'now')"
    )
    conn.commit()
    row = conn.execute("SELECT * FROM conversations").fetchone()
    assert row["title"] == "t"
    conn.close()


def test_database_file_persists_across_connections(tmp_path):
    db_path = tmp_path / "companion.db"
    conn = get_connection(str(db_path))
    init_db(conn)
    conn.execute(
        "INSERT INTO conversations (title, created_at, updated_at) VALUES ('t', 'now', 'now')"
    )
    conn.commit()
    conn.close()

    conn2 = sqlite3.connect(str(db_path))
    count = conn2.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
    assert count == 1
    conn2.close()
