# Operations Runbook

## Setup
```bash
uv sync --locked
uv run research-ai init --root ./data
```
`init` initializes SQLite (`PRAGMA user_version=1`) with `0600` permissions, HMAC audit key, and default `admin`, `reviewer`, `researcher`, and `viewer` tokens in `./data/auth.json`.

## Backup, Restore, and Audit Verification
```bash
uv run research-ai backup --root ./data --dest ./backups/latest
uv run research-ai restore --root ./data --backup ./backups/latest
uv run research-ai audit-verify --root ./data
```

## Review Checkpoints & Cancellation
Jobs configured with `require_review=true` pause cleanly at `awaiting_review` before final verification:
- Reviewer/admin inspects interim hypotheses, negative results, and source provenance.
- Approve via `POST /jobs/{job_id}/approve` or `research-ai approve --root ./data --job-id <id>`.
- Long-running or runaway jobs honor `max_wall_seconds`, `max_tool_calls`, and explicit cancellation (`POST /jobs/{job_id}/cancel`).

## Integration Contracts
- **Project 81 (`self-improving-ai-trading-agent`)**: `export_hypotheses_for_trading_agent(db, job_id)` emits schema-validated hypothesis descriptors with sample size, test statistics, and falsification status without sharing database state.
- **Project 82 (`advanced-rag-system`)**: `HTTPProvenanceSourceAdapter` optionally fetches citation-backed chunks from a running Project 82 endpoint when configured, subject to the same SSRF allowlist and SHA-256 provenance verification.
