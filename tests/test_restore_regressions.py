"""Backup validation must complete before healthy live data can be replaced."""

import sqlite3

import pytest

from autonomous_research_ai_system.security import (
    ResearchDatabase,
    ResearchError,
    verify_audit_chain,
)


@pytest.mark.parametrize(
    "damage", ["audit", "key", "bytes", "version", "schema", "missing", "symlink"]
)
def test_invalid_backup_preserves_live_state(tmp_path, damage):
    db = ResearchDatabase(tmp_path / "live")
    with db.transaction() as conn:
        db.append_audit(conn, actor="admin", action="original", payload={})
    backup = tmp_path / "backup"
    db.backup(backup)
    with db.transaction() as conn:
        db.append_audit(conn, actor="admin", action="newer", payload={})
    path = backup / "research.db"
    if damage == "audit":
        with sqlite3.connect(path) as conn:
            conn.execute("UPDATE audit_log SET action='tampered'")
    elif damage == "key":
        (backup / "audit_hmac.key").write_bytes(b"wrong-key")
    elif damage == "bytes":
        path.write_bytes(b"not a SQLite database")
    elif damage == "version":
        with sqlite3.connect(path) as conn:
            conn.execute("PRAGMA user_version=99")
    elif damage == "schema":
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE unexpected(x)")
    elif damage == "missing":
        path.unlink()
    else:
        target = tmp_path / "target"
        path.rename(target)
        path.symlink_to(target)
    before_db = db.db_path.read_bytes()
    before_key = db.hmac_key_path.read_bytes()
    with pytest.raises(ResearchError):
        db.restore(backup)
    assert db.db_path.read_bytes() == before_db
    assert db.hmac_key_path.read_bytes() == before_key
    assert verify_audit_chain(db)[0]
    assert not list(db.root.glob(".restore-*"))


def test_valid_restore_keeps_audit_key_and_reopens(tmp_path, monkeypatch):
    db = ResearchDatabase(tmp_path / "live")
    with db.transaction() as conn:
        db.append_audit(conn, actor="admin", action="original", payload={})
    backup = tmp_path / "backup"
    db.backup(backup)
    key = db.hmac_key_path.read_bytes()
    with db.transaction() as conn:
        db.append_audit(conn, actor="admin", action="newer", payload={})
    monkeypatch.chdir(tmp_path)
    db.restore("backup")
    assert db.hmac_key_path.read_bytes() == key
    db = ResearchDatabase(tmp_path / "live")
    with db.transaction() as conn:
        assert [r[0] for r in conn.execute("SELECT action FROM audit_log")] == ["original"]
    assert verify_audit_chain(db)[0]


def test_interrupted_publication_rolls_back_live_database(tmp_path, monkeypatch):
    db = ResearchDatabase(tmp_path / "live")
    backup = tmp_path / "backup"
    db.backup(backup)
    before = db.db_path.read_bytes()
    original_connect = sqlite3.connect

    class InterruptedConnection(sqlite3.Connection):
        def backup(self, target, **kwargs):
            destination = target.execute("PRAGMA database_list").fetchone()[2]
            if destination == str(db.db_path):

                def interrupt(status, remaining, total):
                    if remaining > 0:
                        raise sqlite3.OperationalError("simulated interrupted publication")

                return super().backup(target, pages=1, progress=interrupt)
            return super().backup(target, **kwargs)

    def connect(*args, **kwargs):
        return original_connect(*args, factory=InterruptedConnection, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    with pytest.raises(ResearchError, match="Invalid backup"):
        db.restore(backup)
    assert db.db_path.read_bytes() == before
