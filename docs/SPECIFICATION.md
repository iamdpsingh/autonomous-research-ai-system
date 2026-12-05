# Autonomous Research AI System — Specification

## 1. Purpose and Scope
Project 83 (`autonomous-research-ai-system`) is a standalone, auditable research engine that converts scoped research questions into traceable execution graphs (DAGs), gathers evidence from isolated local or allowlisted sources, tests explicit falsifiable hypotheses through bounded computational/statistical tools, recovers cleanly from mid-run failures via checkpoints, requires human review checkpoints when configured, and runs an independent verification gate before issuing any final report.

It runs completely standalone offline on deterministic/local datasets and tool sandboxes, while exposing clean export contracts for Project 81 (`self-improving-ai-trading-agent`) hypothesis queues and an optional source adapter compatible with Project 82 (`advanced-rag-system`).

## 2. Core Pipeline
1. **Scoped Question & DAG Planner (`planner.py`)**:
   - Validates scope, token/step/wall-clock budgets, deadline, and workspace boundaries.
   - Generates a typed, acyclic DAG of research tasks (`acquire_sources`, `formulate_hypotheses`, `run_experiments`, `analyze_evidence`, `review_gate`, `independent_verify`).
   - Emits explicit falsifiable hypotheses (`H_i`) with pre-registered primary metrics, null hypotheses, decision thresholds, and required minimum sample sizes.
2. **Source Acquisition & Security Isolation (`security.py`)**:
   - Enforces path traversal protection (must resolve inside the workspace's `corpus_dir` or approved source registry).
   - Blocks SSRF / non-allowlisted URLs (private, loopback, link-local, metadata IPs, non-HTTPS unless explicitly disabled in test fixtures).
   - Computes SHA-256 provenance hashes for every acquired source and scans for prompt-injection payloads attempting tool/policy override.
   - Tracks source stance (`supporting`, `contradicting`, `neutral`) and provenance metadata (`is_self_generated`, `source_origin`) to catch circular self-citations.
3. **Resumable Budgeted Executor (`executor.py`)**:
   - Executes DAG steps sequentially with persisted SQLite checkpoints (`job_checkpoints`).
   - Enforces strict resource caps (`max_steps`, `max_tool_calls`, `max_wall_seconds`, `max_sources`) and graceful cancellation (`cancel_requested`).
   - Provides only allowlisted computational/statistical tools (`descriptive_stats`, `two_sample_ttest`, `ols_regression`, `rolling_sharpe_backtest`, `correlation_matrix`) — no unrestricted shell execution or `eval()`.
   - Supports fault injection / pause / review checkpoints (`awaiting_review`), resuming deterministically from the last committed checkpoint without duplicating completed steps or tool calls.
   - Explicitly classifies hypotheses as `supported`, `falsified`, or `inconclusive` with 95% confidence intervals, p-values, contradictory source flags, and residual uncertainty notes (never concealing negative results).
4. **Independent Verifier (`verifier.py`)**:
   - Runs outside the executor's synthesis step to verify the generated report against raw `sources`, `experiments`, and `hypotheses`:
     - Verifies every cited `source_id` exists in registered sources and matches its SHA-256 provenance digest.
     - Rejects fabricated or unregistered citations.
     - Rejects circular citations (`is_self_generated=True` or report artifacts cited as primary external evidence).
     - Verifies numeric metric claims against recorded tool outputs (`atol=1e-6`).
     - Verifies that negative/contradictory evidence and uncertainty bounds are disclosed when present.
   - Computes a normalized verification scorecard (`pass`/`fail`, rubric scores, violations list).
5. **Security, Audit, and Persistence (`security.py`)**:
   - SQLite storage (`PRAGMA user_version=1`, `PRAGMA foreign_keys=ON`) with `0600` file permissions and HMAC-SHA256 chained `audit_log`.
   - Role-based access control (`admin`, `reviewer`, `researcher`, `viewer`) stored with SHA-256 token digests in `0600` `auth.json`.
   - Atomic backup and restore with HMAC audit verification.
6. **Interfaces**:
   - Python SDK (`ResearchOrchestrator`, `ResearchVerifier`, `ResearchDatabase`, `AuthStore`, `export_hypotheses_for_trading_agent`)
   - FastAPI HTTP service (`create_app`)
   - CLI (`research-ai`)


## Restore safety correction — 2026-12-05

Restore validates a private staging snapshot (SQLite integrity, foreign keys, exact schema/version and HMAC audit chain) before publishing the database through SQLite's transactional backup API. Invalid backups and interrupted publication leave the live database and audit key unchanged. Restore accepts backups belonging to the existing audit-key identity; it never swaps the live key as part of database publication. A backup with a different key is rejected. Disaster recovery on a new host requires securely provisioning the original private audit key before opening the workspace. Keep keys and backups outside Git.
