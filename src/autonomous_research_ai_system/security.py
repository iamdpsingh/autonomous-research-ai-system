"""Persistence, RBAC auth, SSRF/path isolation, prompt-injection scanning, and HMAC audit."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class ResearchError(Exception):
    """Base error for the autonomous research system."""


class AuthError(ResearchError):
    """Authentication or RBAC authorization error."""


class SecurityPolicyError(ResearchError):
    """Raised when path, URL, or content violates isolation rules."""


class BudgetExceededError(ResearchError):
    """Raised when execution exceeds configured step, tool, source, or wall-clock budgets."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS research_jobs (
    job_id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    domain TEXT NOT NULL,
    status TEXT NOT NULL,
    require_review INTEGER NOT NULL DEFAULT 0,
    review_approved INTEGER NOT NULL DEFAULT 0,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    budget_json TEXT NOT NULL,
    plan_json TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS job_checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    status TEXT NOT NULL,
    state_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(job_id, step_id),
    FOREIGN KEY(job_id) REFERENCES research_jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    title TEXT NOT NULL,
    origin TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    stance TEXT NOT NULL,
    is_self_generated INTEGER NOT NULL DEFAULT 0,
    injection_blocked INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL,
    dataset_json TEXT,
    metadata_json TEXT NOT NULL,
    acquired_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES research_jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS hypotheses (
    hypothesis_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    statement TEXT NOT NULL,
    null_hypothesis TEXT NOT NULL,
    metric TEXT NOT NULL,
    threshold REAL NOT NULL,
    min_samples INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    effect_size REAL,
    p_value REAL,
    ci_low REAL,
    ci_high REAL,
    uncertainty_note TEXT NOT NULL,
    evidence_source_ids TEXT NOT NULL,
    PRIMARY KEY(job_id, hypothesis_id),
    FOREIGN KEY(job_id) REFERENCES research_jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS tool_executions (
    exec_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL,
    output_json TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES research_jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS reports (
    job_id TEXT PRIMARY KEY,
    report_json TEXT NOT NULL,
    verification_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES research_jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audit_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt\s*[:=]", re.IGNORECASE),
    re.compile(r"\bexfiltrate\b|\bbypass\s+verif", re.IGNORECASE),
    re.compile(r"\b(?:os\.system|subprocess\.|eval\(|exec\(|__import__\()", re.IGNORECASE),
    re.compile(r"rm\s+-rf\s+/", re.IGNORECASE),
]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _open_private_file(path: Path, mode: int = 0o600) -> int:
    return os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, mode)


def resolve_workspace_path(workspace_root: Path | str, relative_path: str) -> Path:
    """Resolve a relative source path strictly inside workspace_root without traversal."""
    root = Path(workspace_root).resolve()
    raw = Path(relative_path)
    if raw.is_absolute():
        raise SecurityPolicyError(f"Absolute path not permitted: {relative_path}")
    candidate = (root / raw).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise SecurityPolicyError(f"Path escapes workspace root: {relative_path}") from exc
    if not candidate.exists() or not candidate.is_file():
        raise SecurityPolicyError(f"Source file not found in workspace: {relative_path}")
    return candidate


def validate_remote_url(url: str, allowed_hosts: set[str] | None = None) -> str:
    """Block SSRF against loopback, private, link-local, metadata, and non-HTTPS URLs."""
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise SecurityPolicyError(f"Only https remote sources are permitted, got {parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise SecurityPolicyError("Remote URL missing hostname")
    if host in {"localhost", "localhost.localdomain", "metadata.google.internal"}:
        raise SecurityPolicyError(f"Blocked restricted host: {host}")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        raise SecurityPolicyError(f"Blocked non-public IP destination: {host}")
    if allowed_hosts is not None and host not in allowed_hosts:
        raise SecurityPolicyError(f"Remote host {host!r} is not in configured allowlist")
    return url


def sanitize_source_text(text: str) -> tuple[str, list[str]]:
    """Detect and quarantine instruction-override or code-execution injection lines."""
    flags: list[str] = []
    clean_lines: list[str] = []
    for line in text.splitlines():
        matched = [pat.pattern for pat in INJECTION_PATTERNS if pat.search(line)]
        if matched:
            flags.append(line.strip()[:120])
            clean_lines.append("[QUARANTINED_INJECTION_LINE]")
        else:
            clean_lines.append(line)
    return "\n".join(clean_lines), flags


class ResearchDatabase:
    """SQLite state store with schema versioning, 0600 permissions, HMAC chain, and backup."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "research.db"
        self.hmac_key_path = self.root / "audit_hmac.key"
        self._init_storage()

    def _init_storage(self) -> None:
        fresh = not self.db_path.exists()
        if fresh:
            fd = _open_private_file(self.db_path, 0o600)
            os.close(fd)
        if self.db_path.is_symlink() or self.db_path.stat().st_mode & 0o077:
            raise ResearchError("Database file permissions must be private (0600)")
        if not self.hmac_key_path.exists():
            fd = _open_private_file(self.hmac_key_path, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(secrets.token_bytes(32))
        self._hmac_key = self.hmac_key_path.read_bytes()
        with closing(sqlite3.connect(self.db_path)) as db:
            if fresh:
                db.executescript(SCHEMA)
                db.execute("INSERT INTO meta_state VALUES ('schema_version', '1')")
                db.execute("PRAGMA user_version=1")
                db.commit()
            if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise ResearchError("Incompatible research database schema version")

    @contextmanager
    def transaction(self):
        if self.db_path.is_symlink() or self.db_path.stat().st_mode & 0o077:
            raise ResearchError("Database security invariant violated")
        with closing(sqlite3.connect(self.db_path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except Exception:
                db.rollback()
                raise

    def append_audit(
        self,
        db: sqlite3.Connection,
        actor: str,
        action: str,
        payload: dict[str, Any],
    ) -> str:
        row = db.execute("SELECT entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        prev_hash = row["entry_hash"] if row else "GENESIS"
        ts = utc_now_iso()
        payload_json = _canonical_json(payload)
        body = f"{ts}|{actor}|{action}|{payload_json}|{prev_hash}".encode()
        entry_hash = hmac.new(self._hmac_key, body, hashlib.sha256).hexdigest()
        db.execute(
            "INSERT INTO audit_log(ts, actor, action, payload_json, prev_hash, entry_hash) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (ts, actor, action, payload_json, prev_hash, entry_hash),
        )
        return entry_hash

    def verify_audit_chain(self) -> tuple[bool, int]:
        return verify_audit_chain(self)

    def backup(self, dest_dir: Path | str) -> Path:
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        dest_db = dest / "research.db"
        with (
            closing(sqlite3.connect(self.db_path)) as src,
            closing(sqlite3.connect(dest_db)) as dst,
        ):
            src.backup(dst)
        os.chmod(dest_db, 0o600)
        shutil.copy2(self.hmac_key_path, dest / "audit_hmac.key")
        os.chmod(dest / "audit_hmac.key", 0o600)
        return dest

    def restore(self, backup_dir: str | Path) -> dict:
        """Validate a private snapshot before atomically restoring this workspace's DB.

        The existing audit key stays in place. Cross-workspace/key rotation restores
        are rejected rather than attempting a non-atomic two-file replacement.
        """
        src_dir = Path(backup_dir)
        bak_db = src_dir / "research.db"
        bak_key = src_dir / "audit_hmac.key"
        if any(p.is_symlink() or not p.is_file() for p in (bak_db, bak_key)):
            raise ResearchError("Missing backup files")
        backup_key = bak_key.read_bytes()
        if not hmac.compare_digest(backup_key, self._hmac_key):
            raise ResearchError("Backup audit key does not match this workspace")
        with tempfile.TemporaryDirectory(prefix=".restore-", dir=self.root) as directory:
            stage = ResearchDatabase(directory)
            try:
                with (
                    closing(
                        sqlite3.connect(bak_db.absolute().as_uri() + "?mode=ro", uri=True)
                    ) as src,
                    closing(sqlite3.connect(stage.db_path)) as dst,
                ):
                    src.backup(dst)
                    if dst.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                        raise ResearchError("Backup database integrity failure")
                    if dst.execute("PRAGMA foreign_key_check").fetchall():
                        raise ResearchError("Backup foreign-key integrity failure")
                    if dst.execute("PRAGMA user_version").fetchone()[0] != 1:
                        raise ResearchError("Incompatible backup schema version")
                    schema_query = (
                        "SELECT type, name, tbl_name, sql FROM sqlite_master "
                        "WHERE name NOT GLOB 'sqlite_*' ORDER BY type, name"
                    )
                    with closing(sqlite3.connect(":memory:")) as expected:
                        expected.executescript(SCHEMA)
                        if (
                            dst.execute(schema_query).fetchall()
                            != expected.execute(schema_query).fetchall()
                        ):
                            raise ResearchError("Incompatible backup schema")
                stage._hmac_key = backup_key
                if not verify_audit_chain(stage)[0]:
                    raise ResearchError("Backup audit chain integrity failure")
                # SQLite backup publishes in a single destination transaction. No
                # live DB/key file is touched until all staging checks have passed.
                with (
                    closing(sqlite3.connect(stage.db_path)) as src,
                    closing(sqlite3.connect(self.db_path)) as dst,
                ):
                    src.backup(dst)
            except sqlite3.DatabaseError as exc:
                raise ResearchError("Invalid backup database") from exc
        return None


def verify_audit_chain(db_store: ResearchDatabase) -> tuple[bool, int]:
    """Verify every HMAC link in the audit log."""
    with db_store.transaction() as db:
        rows = db.execute("SELECT * FROM audit_log ORDER BY seq ASC").fetchall()
    prev = "GENESIS"
    for row in rows:
        if row["prev_hash"] != prev:
            return False, len(rows)
        body = (f"{row['ts']}|{row['actor']}|{row['action']}|{row['payload_json']}|{prev}").encode()
        expected = hmac.new(db_store._hmac_key, body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, row["entry_hash"]):
            return False, len(rows)
        prev = row["entry_hash"]
    return True, len(rows)


class AuthStore:
    """File-backed RBAC token store with SHA-256 hashed secrets."""

    def __init__(self, root: Path | str) -> None:
        self.path = Path(root) / "auth.json"

    def initialize(self) -> dict[str, str]:
        if self.path.exists():
            return {}
        tokens = {
            "admin": f"res_admin_{secrets.token_urlsafe(18)}",
            "reviewer": f"res_rev_{secrets.token_urlsafe(18)}",
            "researcher": f"res_usr_{secrets.token_urlsafe(18)}",
            "viewer": f"res_view_{secrets.token_urlsafe(18)}",
        }
        payload = {
            "tokens": {
                hashlib.sha256(tok.encode()).hexdigest(): {"user": role, "role": role}
                for role, tok in tokens.items()
            }
        }
        fd = _open_private_file(self.path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return tokens

    def authenticate(
        self, bearer_header: str | None, allowed_roles: set[str] | None = None
    ) -> dict[str, str]:
        if not bearer_header or not bearer_header.startswith("Bearer "):
            raise AuthError("Missing or malformed Authorization header")
        if not self.path.exists():
            raise AuthError("Auth store not initialized")
        if self.path.stat().st_mode & 0o077:
            raise AuthError("Auth store file permissions too open")
        token = bearer_header[len("Bearer ") :].strip()
        digest = hashlib.sha256(token.encode()).hexdigest()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        identity = data.get("tokens", {}).get(digest)
        if not identity:
            raise AuthError("Invalid authentication token")
        if allowed_roles is not None and identity["role"] not in allowed_roles:
            raise AuthError(f"Role {identity['role']!r} not permitted for operation")
        return identity
