# Autonomous Research AI System — Specification (v1.0.0)

## 1. Purpose and Scope

Project 83 (`autonomous-research-ai-system`) is a standalone, auditable research engine that converts scoped research questions into traceable topological-wave execution graphs (DAGs), ingests and chunks isolated local or allowlisted sources, tests explicit falsifiable hypotheses through 14 allowlisted computational/statistical tools (including an AST-validated subprocess Python sandbox), recovers deterministically via SQLite checkpoints, enforces human review gates when configured, and runs an independent re-execution verification gate before issuing any final report.

It runs standalone and offline on deterministic/local datasets and tool sandboxes using `DeterministicResearchProvider`, while supporting optional OpenAI-compatible reasoning endpoints (`OpenAICompatibleProvider`), schema-validated hypothesis exports for Project 81 (`self-improving-ai-trading-agent`), and an optional SSRF-guarded source adapter compatible with Project 82 (`advanced-rag-system`).

---

## 2. Architecture Modules (`src/autonomous_research_ai_system/`)

### 2.1 Pluggable Model Providers (`models.py`)
- **`ResearchModelProvider`** (`Protocol`): Unified `generate_structured(task_type, system_prompt, user_prompt, context)` interface returning a `ModelResponse(content, usage, raw_text)` with `ModelUsage(prompt_tokens, completion_tokens, cost_usd, latency_ms, provider, model)`.
- **`SUPPORTED_TASK_TYPES`**: `decompose_question`, `formulate_hypotheses`, `select_tools`, `synthesize_findings`, `refine_hypothesis`.
- **`SUPPORTED_DOMAINS`**: `quant_finance`, `scientific`, `software_engineering`, `cybersecurity`, `general`.
- **`DeterministicResearchProvider`**: Zero-network, deterministic offline structured reasoning across all 5 task types and 5 domains (`cost_usd=0.0`).
- **`OpenAICompatibleProvider`**: Targets `<base_url>/chat/completions` via `httpx.Client` with `response_format={"type": "json_object"}` and `temperature=0.0`:
  - Extracts JSON from raw responses or fenced Markdown ```` ```json ```` blocks.
  - Retries transient transport/timeout errors and HTTP `429`, `500`, `502`, `503`, `504` with exponential backoff (`backoff_base_s * 2**attempt`).
  - Scrubs API keys (`[REDACTED]`) from `__repr__` and all raised error messages.
  - Estimates token cost per 1M tokens and supports `fallback_to_deterministic=True` and custom `httpx.BaseTransport`.
- **`build_model_provider(provider=None, **kwargs)`**: Factory reading `RESEARCH_LLM_PROVIDER` (default `"deterministic"`), `RESEARCH_LLM_BASE_URL`, `RESEARCH_LLM_API_KEY`, and `RESEARCH_LLM_MODEL`.

### 2.2 Dynamic Topological-Wave DAG Planner (`planner.py`)
- **Models**: `PlanStep` (includes `depends_on`, `tool_name`, `branch_id`, `parallel_group`, `timeout_seconds`, `max_retries`, `params`), `HypothesisSpec` (`hypothesis_id`, `statement`, `null_hypothesis`, `metric`, `threshold`, `min_samples`, `domain`, `target_tool`, `correction_group`), and `ResearchPlan`.
- **`SUPPORTED_WORKFLOW_PROFILES`**: `standard`, `deep`, `multi_branch`, `quant_finance`, `scientific`, `software_engineering`, `cybersecurity`.
- **DAG Validation & Scheduling**:
  - `validate_dag(steps)` verifies unique `step_id`s, resolved dependencies, and acyclicity via Kahn's algorithm.
  - `topological_waves(steps)` partitions steps into deterministic parallelizable execution waves.
- **Workflow Profiles (`build_research_plan`)**:
  - `standard`: 6 sequential steps (`step_1_acquire_sources` → `step_2_register_hypotheses` → `step_3_run_experiments` → `step_4_analyze_evidence` → `step_5_review_gate` → `step_6_independent_verify`).
  - `deep` / `multi_branch` / domain profiles: Fans out after hypothesis registration into 4 parallel branches (`step_3a_primary_experiment`, `step_3b_robustness_check`, `step_3c_multiple_testing`, `step_3d_claim_contradiction_scan`) before converging on `step_4_analyze_evidence`, `step_5_review_gate`, and `step_6_independent_verify`.
- **Adaptive Refinement**: `build_adaptive_followup_step(...)` invokes the provider's `refine_hypothesis` task to generate a non-parametric or out-of-sample `adaptive_followup` step when an initial hypothesis is falsified or underpowered.

### 2.3 Hybrid Retrieval & Claim/Cycle Graph (`retrieval.py`)
- **Multi-Format Parsing (`parse_workspace_source`)**: Supports `SUPPORTED_SOURCE_EXTENSIONS` (`.json`, `.jsonl`, `.csv`, `.md`, `.txt`), computing raw SHA-256 provenance digests, parsing numeric columns/datasets, extracting citations/references, and sanitizing source text.
- **Provenance Chunking (`chunk_source_text`)**: Splits text on paragraph/sentence boundaries (`max_chars=400` default) into `source_chunks` with per-chunk SHA-256 digests and token counts.
- **Hybrid Search (`HybridRetriever`)**: Indexes chunks with both BM25 (`k1=1.5`, `b=0.75`) and scikit-learn `TfidfVectorizer` cosine similarity, ranking by `bm25_weight * bm25_norm + (1 - bm25_weight) * tfidf_scores`.
- **Claim & Contradiction Analysis**:
  - `extract_claims(source_id, text, dataset, declared_stance)` extracts directional polarity (`positive`, `negative`, `neutral`) and quantitative metrics from text and datasets.
  - `detect_contradictions(sources, claims)` identifies `explicit_stance`, `stance_claim_mismatch`, and `implicit_polarity_conflict` across primary (`is_self_generated=False`) sources.
- **Citation Cycle Graph (`detect_citation_cycles`)**: Finds all elementary directed cycles in `(from_id, to_id)` `citation_edges` via DFS.

### 2.4 Allowlisted Statistical Tools & Isolated Python Sandbox (`tools.py`)
`run_sandboxed_tool(tool_name, payload)` permits only the 14 tools in `ALLOWED_TOOLS` (documented in `TOOL_SCHEMAS`):

| Tool | Domain | Purpose |
| --- | --- | --- |
| `descriptive_stats` | `general` | One-sample mean, std, 1-sample t-test, 95% CI |
| `two_sample_ttest` | `general` | Welch two-sample t-test (`treatment` vs `control`) |
| `ols_regression` | `general` | Ridge-stabilized (`alpha=1e-6`) linear regression, slope, $R^2$, Pearson p-value |
| `rolling_sharpe_backtest` | `quant_finance` | Annualized Sharpe ratio backtest over `returns` |
| `correlation_matrix` | `general` | Correlation matrix and lead-pair Pearson significance |
| `walk_forward_backtest` | `quant_finance` | In-sample/OOS Sharpe, OOS Sortino, max drawdown, Calmar ratio, IS-to-OOS decay |
| `bootstrap_ci` | `quant_finance` | Seeded non-parametric bootstrap 95% CI and permutation p-value |
| `multiple_testing_correction` | `quant_finance` | Benjamini-Hochberg FDR and Bonferroni p-value adjustment + Wilson CI |
| `mann_whitney_u` | `science` | Non-parametric Mann-Whitney U test with rank-biserial correlation & bootstrap CI |
| `anova_oneway` | `science` | One-way ANOVA F-test with $\eta^2$ effect size & bootstrap CI |
| `meta_analysis_pool` | `science` | Inverse-variance fixed-effect pooling with Cochran's $Q$ and $I^2$ |
| `latency_percentile_eval` | `software_engineering` | `p50`/`p95`/`p99` latency profiling and Welch t-test vs baseline |
| `anomaly_zscore_scan` | `cybersecurity` | Robust MAD/z-score anomaly detection with severity weights and Wilson CI |
| `sandbox_python_exec` | `general` | AST-validated isolated `python -I` subprocess execution |

- **AST & Subprocess Sandbox (`validate_sandbox_ast`, `_SANDBOX_RUNNER`)**:
  - Allows imports only from `math`, `statistics`, and `numpy`; forbids relative/wildcard imports, private/dunder identifiers or attributes (`_*`), `While` loops, `Global`/`Nonlocal`, and dangerous builtins (`eval`, `exec`, `open`, `compile`, `__import__`, `getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars`, `system`, `popen`, `subprocess`, `breakpoint`, `input`, `dir`, `memoryview`).
  - Runs in `[sys.executable, "-I", "-c", ...]` with `5.0s` wall timeout, `RLIMIT_CPU=4s`, `RLIMIT_AS=2GiB`, and validates finite numeric outputs (`effect_size`, `p_value`, `ci_low`, `ci_high`, `n_samples`).

### 2.5 Wave Executor & Telemetry (`executor.py`)
- **`ResearchOrchestrator`**: Coordinates source loading, DAG wave execution via `ThreadPoolExecutor` (up to 4 parallel steps per wave), dataset payload adaptation (`_adapt_payload_for_tool`), step retries (`max_retries`), SQLite checkpointing (`job_checkpoints`), cancellation checks, review pauses (`awaiting_review`), and final independent verification.
- **`ResearchBudget`**: Enforces `max_steps`, `max_tool_calls`, `max_wall_seconds`, `max_sources`, `require_review`, `max_tokens`, `max_cost_usd`, and `max_retries`.
- **Verdict Classification**: Hypotheses require `n_samples >= min_samples` and zero primary-source contradictions; otherwise classified `inconclusive`. With adequate samples and no contradictions, `p_value < 0.05` and `effect_size > threshold` yields `supported`; otherwise `falsified` with explicit negative-result disclosure. In `deep` profile with multiple tool runs, Benjamini-Hochberg FDR adjustment (`multiple_testing_correction`) is computed during `analyze_evidence`.
- **Telemetry & Introspection**: Records per-step `step_telemetry` (`duration_ms`, `tokens_in`, `tokens_out`, `cost_usd`, `retries`, `status`, `error_code`) and `budget_usage_json`; exposes `list_jobs`, `get_job_details`, `get_job_telemetry`, and `get_job_events`.

### 2.6 Independent Verifier & Contracts (`verifier.py`)
- **`ResearchVerifier.verify_report(db_store, job_id, candidate_report)`**: Runs outside synthesis to verify:
  1. **Citation integrity**: Rejects missing, `fabricated_citation:<id>`, `circular_citation:<id>` (`is_self_generated=1`), and `provenance_mismatch:<id>` (SHA-256 mismatch).
  2. **Provenance graph**: Rejects transitive cycles in `citation_edges` via `detect_citation_cycles` (`circular_citation_graph`).
  3. **Independent re-computation & statistical bounds**: Checks `0 <= p_value <= 1`, `ci_low <= effect_size <= ci_high` (`atol=1e-6`), and independently re-executes every tool via `run_sandboxed_tool` (`recomputation_mismatch:<exec_id>` if `effect_size` or `p_value` differs by `> 1e-6`).
  4. **Hypothesis & sample rigor**: Verifies stored verdicts/metrics and rejects `supported` verdicts with `n_samples < min_samples` (`insufficient_sample_verdict:<hid>`).
  5. **Transparency**: Requires `uncertainty_summary` and (whenever falsified/inconclusive hypotheses or contradictions exist) `negative_results_summary`.
  - Produces `VerificationResult` with 5-dimension `scorecard` (`citation`, `reproducibility`, `statistical_rigor`, `transparency`, `provenance_graph`), `rubric_score`, `recomputed_checks`, and `violations`.
- **Contracts**:
  - `export_hypotheses_for_trading_agent(db_store, job_id)` (Project 81 contract; verified reports only).
  - `export_research_bundle(db_store, job_id)` (version `1.0.0` JSON + canonical SHA-256 + rendered `markdown_report`).
  - `HTTPProvenanceSourceAdapter` (optional Project 82 adapter enforcing `validate_remote_url`, `sanitize_source_text`, and SHA-256 digesting).

### 2.7 Schema v2, Migrations & Hardened Security (`security.py`)
- **SQLite Schema v2 (`SCHEMA_VERSION = 2`)**: `PRAGMA user_version=2`, `PRAGMA foreign_keys=ON`, `0600` private files opened with `O_NOFOLLOW`.
  - Core & v2 tables: `research_jobs` (with `workflow_profile`, `budget_usage_json`), `job_checkpoints`, `sources`, `source_chunks`, `claims`, `citation_edges`, `step_telemetry`, `hypotheses`, `tool_executions`, `reports`, `audit_log` (HMAC-SHA256 chained), and `meta_state`.
  - **`ResearchDatabase.migrate_if_needed()`**: Atomically (`BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK`) upgrades `user_version=1` databases to `user_version=2` while preserving existing rows and HMAC audit chains.
- **Path & URL Isolation**:
  - `resolve_workspace_path(workspace_root, relative_path, max_bytes=10_000_000)`: Rejects null bytes, absolute paths, symlink components, root escapes, missing/non-file paths, and files exceeding `max_bytes`.
  - `validate_remote_url(url, allowed_hosts=None, resolve_dns=False)`: Enforces `https`, rejects embedded credentials, blocks `localhost`/`.localhost`/`metadata.google.internal`, IPv4 private/loopback/link-local/multicast/reserved, IPv6 `::1`, ULA `fc00::/7`, link-local `fe80::/10`, IPv4-mapped non-public addresses, and optionally checks host allowlists and DNS resolution.
- **Prompt-Injection Firewall**:
  - `scan_prompt_injection(text)` & `sanitize_source_text(text)`: Strips zero-width characters (`\u200b`, `\u200c`, `\u200d`, `\ufeff`), decodes and scans suspicious base64 payloads, and quarantines lines (`[QUARANTINED_INJECTION_LINE]`) matching `instruction_override`, `exfiltration_bypass`, `code_execution`, `role_delimiter` (`<|im_start|>`, `### SYSTEM:`, `<<SYS>>`, `[INST]`, `</system>`), or `encoded_payload`.
- **RBAC Auth (`AuthStore`)**: Stores SHA-256 hashes of role-prefixed bearer tokens (`admin`, `reviewer`, `researcher`, `viewer`) in `0600` `auth.json` with atomic `rotate_token(role)` and `list_identities()`.

### 2.8 Interfaces (`api.py`, `ui.py`, `cli.py`)
- **FastAPI Service (`create_app`)**:
  - Public/UI: `GET /`, `GET /ui` (offline-capable HTML/CSS/JS Research Workbench), `GET /health`.
  - Authenticated (`Bearer` token RBAC): `GET /tools`, `GET /metrics`, `GET /jobs`, `POST /jobs` (`admin`, `researcher`), `POST /jobs/{job_id}/run` (`admin`, `researcher`), `POST /jobs/{job_id}/approve` (`admin`, `reviewer`), `POST /jobs/{job_id}/cancel` (`admin`, `researcher`), `GET /jobs/{job_id}`, `GET /jobs/{job_id}/telemetry`, `GET /jobs/{job_id}/events` (SSE stream emitting `checkpoint`, `telemetry`, `audit`, and `end` events), `GET /jobs/{job_id}/export-trading`, `GET /jobs/{job_id}/export-bundle`, `GET /audit/verify` (`admin`, `reviewer`), `POST /auth/rotate` (`admin`).
- **CLI (`research-ai`)**: `init`, `migrate`, `serve`, `submit`, `run`, `run-fixture`, `status`, `jobs`, `approve`, `export`, `backup`, `restore`, `audit-verify`.

---

## Restore safety correction — 2026-12-05

Restore validates a private staging snapshot (SQLite integrity, foreign keys, exact schema/version and HMAC audit chain) before publishing the database through SQLite's transactional backup API. Invalid backups and interrupted publication leave the live database and audit key unchanged. Restore accepts backups belonging to the existing audit-key identity; it never swaps the live key as part of database publication. A backup with a different key is rejected. Disaster recovery on a new host requires securely provisioning the original private audit key before opening the workspace. Keep keys and backups outside Git.
