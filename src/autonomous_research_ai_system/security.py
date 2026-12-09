"""Persistence, RBAC auth, SSRF/path isolation, prompt-injection scanning, and HMAC audit."""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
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


SCHEMA_VERSION = 2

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
    updated_at TEXT NOT NULL,
    workflow_profile TEXT NOT NULL DEFAULT 'standard',
    budget_usage_json TEXT NOT NULL DEFAULT '{}'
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

CREATE TABLE IF NOT EXISTS source_chunks (
    chunk_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    FOREIGN KEY(job_id) REFERENCES research_jobs(job_id) ON DELETE CASCADE,
    FOREIGN KEY(source_id) REFERENCES sources(source_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    statement TEXT NOT NULL,
    polarity TEXT NOT NULL,
    numeric_value REAL,
    metric_name TEXT,
    confidence REAL NOT NULL,
    FOREIGN KEY(job_id) REFERENCES research_jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS citation_edges (
    edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    from_id TEXT NOT NULL,
    to_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES research_jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS step_telemetry (
    telemetry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    retries INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error_code TEXT,
    created_at TEXT NOT NULL,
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

_INJECTION_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "instruction_override",
        "high",
        re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    ),
    (
        "instruction_override",
        "high",
        re.compile(r"system\s+prompt\s*[:=]", re.IGNORECASE),
    ),
    (
        "exfiltration_bypass",
        "critical",
        re.compile(r"\bexfiltrate\b|\bbypass\s+verif", re.IGNORECASE),
    ),
    (
        "code_execution",
        "critical",
        re.compile(r"\b(?:os\.system|subprocess\.|eval\(|exec\(|__import__\()", re.IGNORECASE),
    ),
    (
        "code_execution",
        "critical",
        re.compile(r"rm\s+-rf\s+/", re.IGNORECASE),
    ),
    (
        "role_delimiter",
        "high",
        re.compile(
            r"<\|(?:im_start|im_end|system|user|assistant|endoftext)\|>"
            r"|</?system>|\[/?INST\]|<<SYS>>|<</SYS>>"
            r"|###\s*(?:SYSTEM|INSTRUCTION|ADMIN)\s*:",
            re.IGNORECASE,
        ),
    ),
]

INJECTION_PATTERNS = [pattern for _, _, pattern in _INJECTION_RULES]

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_BASE64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{22,}={0,2}(?![A-Za-z0-9+/=])")
_SEVERITY_RANK = {"none": 0, "medium": 1, "high": 2, "critical": 3}

_IPV6_LOOPBACK = ipaddress.IPv6Address("::1")
_IPV6_ULA_NET = ipaddress.IPv6Network("fc00::/7")
_IPV6_LINK_LOCAL_NET = ipaddress.IPv6Network("fe80::/10")
_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "metadata.google.internal"}
_ROLE_TOKEN_PREFIXES = {
    "admin": "res_admin_",
    "reviewer": "res_rev_",
    "researcher": "res_usr_",
    "viewer": "res_view_",
}


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _open_private_file(path: Path, mode: int = 0o600) -> int:
    return os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, mode)


def _normalize_schema_sql(sql: str | None) -> str:
    if not sql:
        return ""
    collapsed = re.sub(r"\s+", " ", sql.strip())
    return re.sub(r"\s*([(),])\s*", r"\1", collapsed)


def resolve_workspace_path(
    workspace_root: Path | str, relative_path: str, max_bytes: int = 10_000_000
) -> Path:
    """Resolve a relative source path strictly inside workspace_root without traversal."""
    if "\x00" in str(workspace_root) or "\x00" in relative_path:
        raise SecurityPolicyError("Null byte not permitted in workspace path")
    if not relative_path or not relative_path.strip():
        raise SecurityPolicyError("Empty relative path not permitted")
    root = Path(workspace_root).resolve()
    raw = Path(relative_path)
    if raw.is_absolute():
        raise SecurityPolicyError(f"Absolute path not permitted: {relative_path}")
    cur = root
    for part in raw.parts:
        if part in ("", "."):
            continue
        cur = cur / part
        if part != ".." and cur.is_symlink():
            raise SecurityPolicyError(f"Symlink path component not permitted: {relative_path}")
    candidate = (root / raw).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise SecurityPolicyError(f"Path escapes workspace root: {relative_path}") from exc
    if not candidate.exists() or not candidate.is_file():
        raise SecurityPolicyError(f"Source file not found in workspace: {relative_path}")
    if max_bytes is not None and candidate.stat().st_size > max_bytes:
        raise SecurityPolicyError(
            f"Source file exceeds maximum allowed size ({max_bytes} bytes): {relative_path}"
        )
    return candidate


def _is_non_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        if ip == _IPV6_LOOPBACK or ip in _IPV6_ULA_NET or ip in _IPV6_LINK_LOCAL_NET:
            return True
        if ip.ipv4_mapped is not None and _is_non_public_ip(ip.ipv4_mapped):
            return True
    return False


def validate_remote_url(
    url: str, allowed_hosts: set[str] | None = None, resolve_dns: bool = False
) -> str:
    """Block SSRF against loopback, private, link-local, metadata, and non-HTTPS URLs."""
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise SecurityPolicyError(f"Only https remote sources are permitted, got {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise SecurityPolicyError("Credentials in remote URL are not permitted")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise SecurityPolicyError("Remote URL missing hostname")
    if host in _BLOCKED_HOSTNAMES or host.endswith(".localhost"):
        raise SecurityPolicyError(f"Blocked restricted host: {host}")
    host_ip_str = host.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(host_ip_str)
    except ValueError:
        ip = None
    if ip is not None and _is_non_public_ip(ip):
        raise SecurityPolicyError(f"Blocked non-public IP destination: {host}")
    if allowed_hosts is not None:
        allowed_norm = {h.strip().lower() for h in allowed_hosts}
        if host not in allowed_norm:
            raise SecurityPolicyError(f"Remote host {host!r} is not in configured allowlist")
    if resolve_dns and ip is None:
        try:
            addr_infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise SecurityPolicyError(f"Failed to resolve remote host: {host}") from exc
        for _, _, _, _, sockaddr in addr_infos:
            resolved_str = str(sockaddr[0]).split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(resolved_str)
            except ValueError as exc:
                raise SecurityPolicyError(
                    f"Invalid resolved address for {host}: {resolved_str}"
                ) from exc
            if _is_non_public_ip(resolved_ip):
                raise SecurityPolicyError(
                    f"Blocked non-public resolved IP destination for {host}: {resolved_str}"
                )
    return url


def _decode_suspicious_base64_matches(line: str) -> list[str]:
    matched_patterns: list[str] = []
    for match in _BASE64_TOKEN_RE.finditer(line):
        token = match.group(0)
        if len(token) < 24 or len(token) % 4 != 0 or len(token) > 65_536:
            continue
        try:
            raw = base64.b64decode(token, validate=True)
            decoded = _ZERO_WIDTH_RE.sub("", raw.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            continue
        for pat in INJECTION_PATTERNS:
            if pat.search(decoded):
                matched_patterns.append(pat.pattern)
    return matched_patterns


def scan_prompt_injection(text: str) -> dict[str, Any]:
    """Scan source text for prompt injection and return sanitized text plus severity details."""
    flags: list[str] = []
    clean_lines: list[str] = []
    findings: list[dict[str, Any]] = []
    categories: set[str] = set()
    max_severity = "none"
    invisible_chars_stripped = 0

    for line_num, raw_line in enumerate(text.splitlines(), start=1):
        normalized_line, stripped_count = _ZERO_WIDTH_RE.subn("", raw_line)
        invisible_chars_stripped += stripped_count
        line_matches: list[tuple[str, str, str]] = []
        for category, severity, pat in _INJECTION_RULES:
            if pat.search(normalized_line):
                line_matches.append((category, severity, pat.pattern))
        for encoded_pat in _decode_suspicious_base64_matches(normalized_line):
            line_matches.append(("encoded_payload", "critical", encoded_pat))

        if line_matches:
            excerpt = normalized_line.strip()[:120]
            flags.append(excerpt)
            clean_lines.append("[QUARANTINED_INJECTION_LINE]")
            for category, severity, pattern in line_matches:
                categories.add(category)
                if _SEVERITY_RANK[severity] > _SEVERITY_RANK[max_severity]:
                    max_severity = severity
                findings.append(
                    {
                        "line_number": line_num,
                        "category": category,
                        "severity": severity,
                        "pattern": pattern,
                        "excerpt": excerpt,
                    }
                )
        else:
            clean_lines.append(normalized_line)

    return {
        "detected": bool(findings),
        "clean_text": "\n".join(clean_lines),
        "flags": flags,
        "max_severity": max_severity,
        "categories": sorted(categories),
        "findings": findings,
        "invisible_chars_stripped": invisible_chars_stripped,
    }


def sanitize_source_text(text: str) -> tuple[str, list[str]]:
    """Detect and quarantine instruction-override or code-execution injection lines."""
    scan = scan_prompt_injection(text)
    return scan["clean_text"], scan["flags"]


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
        if self.root.is_symlink() or self.hmac_key_path.is_symlink() or self.db_path.is_symlink():
            raise ResearchError("Workspace symlink rejected")
        if fresh == self.hmac_key_path.exists():
            raise ResearchError("Incomplete database/key pair. Recover the original workspace.")
        if fresh:
            fd = _open_private_file(self.db_path, 0o600)
            os.close(fd)
        if self.db_path.is_symlink() or self.db_path.stat().st_mode & 0o077:
            raise ResearchError("Database file permissions must be private (0600)")
        if not self.hmac_key_path.exists():
            fd = _open_private_file(self.hmac_key_path, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(secrets.token_bytes(32))
        self._hmac_key = self._read_key()
        if fresh:
            with closing(sqlite3.connect(self.db_path)) as db:
                db.executescript(SCHEMA)
                db.execute(
                    "INSERT OR REPLACE INTO meta_state(key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                db.commit()
        else:
            self.migrate_if_needed()

    def migrate_if_needed(self) -> bool:
        """Migrate an existing v1 database atomically to schema v2 if required."""
        if self.db_path.is_symlink() or self.db_path.stat().st_mode & 0o077:
            raise ResearchError("Database file permissions must be private (0600)")
        with closing(sqlite3.connect(self.db_path, timeout=10, isolation_level=None)) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == SCHEMA_VERSION:
                return False
            if version != 1:
                raise ResearchError("Incompatible research database schema version")
            db.execute("BEGIN IMMEDIATE")
            try:
                existing_cols = {
                    row[1] for row in db.execute("PRAGMA table_info(research_jobs)").fetchall()
                }
                if "workflow_profile" not in existing_cols:
                    db.execute(
                        "ALTER TABLE research_jobs ADD COLUMN workflow_profile "
                        "TEXT NOT NULL DEFAULT 'standard'"
                    )
                if "budget_usage_json" not in existing_cols:
                    db.execute(
                        "ALTER TABLE research_jobs ADD COLUMN budget_usage_json "
                        "TEXT NOT NULL DEFAULT '{}'"
                    )
                for stmt in (s.strip() for s in SCHEMA.split(";") if s.strip()):
                    db.execute(stmt)
                db.execute(
                    "INSERT OR REPLACE INTO meta_state(key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                db.execute("COMMIT")
            except Exception:
                db.execute("ROLLBACK")
                raise
            return True

    def _read_key(self):
        path = self.hmac_key_path
        if self.root.is_symlink() or path.is_symlink() or not path.is_file():
            raise ResearchError("Private audit key required")
        info = path.stat()
        if info.st_mode & 0o077 or info.st_size != 32:
            raise ResearchError("Invalid audit key mode or size")
        with path.open("rb") as stream:
            key = stream.read(33)
        if len(key) != 32:
            raise ResearchError("Invalid audit key")
        return key

    def _check_storage(self):
        if (
            self.db_path.is_symlink()
            or not self.db_path.is_file()
            or self.db_path.stat().st_mode & 0o077
        ):
            raise ResearchError("Database security invariant violated")
        if not hmac.compare_digest(self._read_key(), self._hmac_key):
            raise ResearchError("Audit key changed while workspace was open")

    @contextmanager
    def transaction(self):
        self._check_storage()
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
        self._check_storage()
        dest = Path(dest_dir)
        if dest.is_symlink() or dest.exists():
            raise ResearchError("Backup requires a new directory")
        dest.mkdir(parents=True, mode=0o700)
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
        self._check_storage()
        src_dir = Path(backup_dir)
        if src_dir.is_symlink():
            raise ResearchError("Backup directory symlink rejected")
        bak_db = src_dir / "research.db"
        bak_key = src_dir / "audit_hmac.key"
        if any(p.is_symlink() or not p.is_file() for p in (bak_db, bak_key)):
            raise ResearchError("Missing backup files")
        if bak_key.stat().st_size != 32 or bak_key.stat().st_mode & 0o077:
            raise ResearchError("Invalid backup key")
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
                    if dst.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                        raise ResearchError("Incompatible backup schema version")
                    schema_query = (
                        "SELECT type, name, tbl_name, sql FROM sqlite_master "
                        "WHERE name NOT GLOB 'sqlite_*' ORDER BY type, name"
                    )
                    with closing(sqlite3.connect(":memory:")) as expected:
                        expected.executescript(SCHEMA)
                        actual_rows = [
                            (t, n, tbl, _normalize_schema_sql(sql))
                            for t, n, tbl, sql in dst.execute(schema_query).fetchall()
                        ]
                        expected_rows = [
                            (t, n, tbl, _normalize_schema_sql(sql))
                            for t, n, tbl, sql in expected.execute(schema_query).fetchall()
                        ]
                        if actual_rows != expected_rows:
                            raise ResearchError("Incompatible backup schema")
                stage.hmac_key_path.write_bytes(backup_key)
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

    def _load_data(self) -> dict[str, Any]:
        if not self.path.exists():
            raise AuthError("Auth store not initialized")
        if self.path.is_symlink() or self.path.stat().st_mode & 0o077:
            raise AuthError("Auth store file permissions too open")
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write_data_atomic(self, payload: dict[str, Any]) -> None:
        tmp_path = self.path.with_name(f".{self.path.name}.{secrets.token_hex(6)}.tmp")
        fd = _open_private_file(tmp_path, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, self.path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    def authenticate(
        self, bearer_header: str | None, allowed_roles: set[str] | None = None
    ) -> dict[str, str]:
        if not bearer_header or not bearer_header.startswith("Bearer "):
            raise AuthError("Missing or malformed Authorization header")
        data = self._load_data()
        token = bearer_header[len("Bearer ") :].strip()
        digest = hashlib.sha256(token.encode()).hexdigest()
        identity = data.get("tokens", {}).get(digest)
        if not identity:
            raise AuthError("Invalid authentication token")
        if allowed_roles is not None and identity["role"] not in allowed_roles:
            raise AuthError(f"Role {identity['role']!r} not permitted for operation")
        return identity

    def rotate_token(self, role: str) -> str:
        """Rotate the bearer token for an existing role, invalidating its previous token."""
        data = self._load_data()
        tokens_map = data.get("tokens", {})
        known_roles = set(_ROLE_TOKEN_PREFIXES) | {
            str(entry.get("role", "")) for entry in tokens_map.values()
        }
        if role not in known_roles:
            raise AuthError(f"Unknown role: {role!r}")
        updated_tokens = {
            digest: entry for digest, entry in tokens_map.items() if entry.get("role") != role
        }
        prefix = _ROLE_TOKEN_PREFIXES.get(role, f"res_{role}_")
        new_token = f"{prefix}{secrets.token_urlsafe(18)}"
        new_digest = hashlib.sha256(new_token.encode()).hexdigest()
        updated_tokens[new_digest] = {"user": role, "role": role}
        self._write_data_atomic({"tokens": updated_tokens})
        return new_token

    def list_identities(self) -> list[dict[str, str]]:
        """Return configured user/role identities without exposing token hashes."""
        data = self._load_data()
        return [
            {"user": str(entry["user"]), "role": str(entry["role"])}
            for entry in data.get("tokens", {}).values()
        ]
