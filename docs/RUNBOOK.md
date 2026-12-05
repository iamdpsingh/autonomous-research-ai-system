# Operations Runbook (v1.0.0)

## 1. Setup & Initialization
```bash
uv sync --locked
uv run research-ai init --root ./data
```
`init` creates `./data/research.db` (`PRAGMA user_version=2`, `PRAGMA foreign_keys=ON`, `0600` permissions), `./data/audit_hmac.key` (`0600`), and `./data/auth.json` (`0600`) with SHA-256 hashed bearer tokens for `admin`, `reviewer`, `researcher`, and `viewer`.

## 2. Schema Migration (v1 -> v2)
Existing v1 databases (`PRAGMA user_version=1`) migrate automatically when opened via `ResearchDatabase(root)` or explicitly via:
```bash
uv run research-ai migrate --root ./data
```
Migration runs atomically inside `BEGIN IMMEDIATE`, adds `workflow_profile` and `budget_usage_json` to `research_jobs`, creates `source_chunks`, `claims`, `citation_edges`, and `step_telemetry`, and preserves existing rows and the HMAC-SHA256 `audit_log` chain.

## 3. FastAPI Server & Web Research Workbench UI
Start the HTTP service and built-in offline Research Workbench UI (default `http://127.0.0.1:8083/` and `/ui`):
```bash
uv run research-ai serve --root ./data --workspace ./corpus --host 127.0.0.1 --port 8083
```
Or via Uvicorn directly:
```bash
RESEARCH_ROOT=./data RESEARCH_WORKSPACE=./corpus uv run uvicorn autonomous_research_ai_system.api:app --host 127.0.0.1 --port 8083
```
In the Workbench UI (`/` or `/ui`):
- Paste any role token (`res_admin_...`, `res_rev_...`, `res_usr_...`, `res_view_...`) into the Bearer Token bar (stored in browser `sessionStorage`).
- Submit `standard` or `deep` / `multi_branch` jobs across `quant_finance`, `scientific`, `software_engineering`, `cybersecurity`, or `general` using inline presets or workspace-relative file paths.
- Inspect topological DAG waves, step telemetry, SSE event streams, hypothesis confidence intervals, negative-result/contradiction disclosures, citation provenance, and verification scorecards.

## 4. CLI Job Lifecycle (`submit`, `run`, `status`, `jobs`, `approve`, `export`)
```bash
# Submit a deep multi-branch job
uv run research-ai submit \
  --root ./data --workspace ./corpus \
  --question "Does post-earnings drift yield positive out-of-sample excess returns?" \
  --domain quant_finance --profile deep --tool two_sample_ttest \
  --source factor_study.json --require-review

# Execute (optionally pause after a step with --stop-after-step)
uv run research-ai run --root ./data --workspace ./corpus --job-id <job_id>

# Approve human review gate
uv run research-ai approve --root ./data --workspace ./corpus --job-id <job_id>

# Resume to completion and independent verification
uv run research-ai run --root ./data --workspace ./corpus --job-id <job_id>

# List jobs and inspect full details + telemetry
uv run research-ai jobs --root ./data --limit 20
uv run research-ai status --root ./data --workspace ./corpus --job-id <job_id>

# Export complete JSON+Markdown research bundle or Project 81 trading hypotheses
uv run research-ai export --root ./data --job-id <job_id> --format bundle --output ./bundle.json
uv run research-ai export --root ./data --job-id <job_id> --format trading
```

## 5. RBAC Token Rotation (`POST /auth/rotate`)
Only `admin` tokens may rotate role bearer tokens (which atomically replaces the role's SHA-256 hash in `auth.json`, invalidating the old token, and records a `token_rotated` audit entry):
```bash
curl -s -X POST http://127.0.0.1:8083/auth/rotate \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"role": "researcher"}'
```

## 6. SSE Event Streaming, Metrics & Health
- **Health**: `GET /health` (unauthenticated health + HMAC audit entry count check).
- **Metrics**: `GET /metrics` (authenticated `admin`/`reviewer`/`researcher`/`viewer`; returns job counts by status, `audit_entries`, `audit_verified`, `total_tool_executions`, `avg_duration_ms`, `total_tokens`, `total_cost_usd`).
- **Job Telemetry**: `GET /jobs/{job_id}/telemetry` (step-level `duration_ms`, `tokens_in`, `tokens_out`, `cost_usd`, `retries`, and aggregate usage).
- **SSE Event Stream**: `GET /jobs/{job_id}/events` (`text/event-stream` emitting `checkpoint`, `telemetry`, and `audit` events followed by `event: end`).
- **Tools Discovery**: `GET /tools` (returns `ALLOWED_TOOLS` and `TOOL_SCHEMAS`).

## 7. Review Checkpoints & Cancellation
Jobs configured with `require_review=true` pause at `awaiting_review` before final verification:
- Reviewer/admin inspects interim hypotheses, negative results, and source provenance.
- Approve via `POST /jobs/{job_id}/approve` or `research-ai approve --root ./data --job-id <id>`, then re-run (`POST /jobs/{job_id}/run` or `research-ai run`).
- Runaway or unneeded jobs honor `max_wall_seconds`, `max_tool_calls`, `max_tokens`, `max_cost_usd`, and explicit cancellation (`POST /jobs/{job_id}/cancel`).

## 8. Backup, Restore, and Audit Verification
```bash
uv run research-ai backup --root ./data --dest ./backups/latest
uv run research-ai restore --root ./data --backup ./backups/latest
uv run research-ai audit-verify --root ./data
```
- Also available via `GET /audit/verify` (`admin` or `reviewer`).
- **Restore Key Continuity**: `restore` validates a staging snapshot (SQLite integrity, foreign keys, `user_version=2`, exact schema, and HMAC audit chain) before atomically publishing via SQLite's backup API. Backups with a mismatched `audit_hmac.key` are rejected; disaster recovery on a new host requires provisioning the original `0600` `audit_hmac.key` before opening the workspace. Keep keys and backups outside Git.

## 9. Optional External Reasoning Provider Configuration
By default, `build_model_provider()` selects `DeterministicResearchProvider` (zero network, offline). To target an OpenAI-compatible `/chat/completions` endpoint:
```bash
export RESEARCH_LLM_PROVIDER=openai
export RESEARCH_LLM_BASE_URL=https://api.openai.com/v1
export RESEARCH_LLM_API_KEY=sk-...
export RESEARCH_LLM_MODEL=gpt-4o-mini
```

## 10. Integration Contracts (Projects 81 & 82)
- **Project 81 (`self-improving-ai-trading-agent`)**: `export_hypotheses_for_trading_agent(db, job_id)` (or `GET /jobs/{job_id}/export-trading` / `research-ai export --format trading`) emits schema-validated hypothesis descriptors with sample size, test statistics, provenance hashes, and falsification status without sharing database state. Requires `verification.passed == True`.
- **Project 82 (`advanced-rag-system`)**: `HTTPProvenanceSourceAdapter` optionally fetches citation-backed chunks from a running Project 82 HTTPS endpoint when configured, enforcing `validate_remote_url` SSRF allowlists, prompt-injection sanitization, and SHA-256 provenance verification.
