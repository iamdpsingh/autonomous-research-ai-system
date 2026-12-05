# Evaluation Benchmark & Acceptance Criteria (v1.0.0)

## Execution Scope & Offline/Mock Boundaries
- **Offline Deterministic Benchmark & Smoke Suites**: `scripts/benchmark.py` and `scripts/smoke.py` execute 100% offline and deterministically without external LLM API keys by using `DeterministicResearchProvider` and local statistical/sandboxed tools.
- **LLM Provider Integration Testing**: `OpenAICompatibleProvider` behavior (JSON object mode, fenced JSON extraction, exponential backoff retries on HTTP `429`/`500`/`502`/`503`/`504`, secret scrubbing as `[REDACTED]`, token/cost estimation, and `fallback_to_deterministic`) is verified deterministically in the test suite via `httpx.MockTransport` unless a live OpenAI-compatible endpoint (`RESEARCH_LLM_PROVIDER=openai`) is explicitly configured.

## 12-Task Multi-Domain & Adversarial Frozen Benchmark (`scripts/benchmark.py`)
The frozen benchmark evaluates end-to-end research correctness, multi-domain statistical tooling, checkpoint recovery, and adversarial defenses offline:

1. **Quant Finance — Supported Factor Alpha**: Cross-sectional factor signal verified across `deep`/walk-forward execution (`supported` verdict, exact numeric reproduction, verifier `PASS`).
2. **Quant Finance — Negative Result Transparency**: Random-walk synthetic series where signal fails (`falsified` verdict, explicit negative-result and uncertainty disclosure, verifier `PASS`).
3. **Scientific — Multi-Study Meta-Analysis**: Cross-study pooling (`meta_analysis_pool` / `mann_whitney_u`) with effect size, heterogeneity ($Q$, $I^2$), and independent re-computation check.
4. **Software Engineering — Latency Regression Evaluation**: `latency_percentile_eval` (`p50`/`p95`/`p99` profiling and Welch t-test) comparing candidate vs baseline latencies.
5. **Cybersecurity — Threat Telemetry Anomaly Scan**: `anomaly_zscore_scan` (robust MAD/z-score detection + Wilson CI) on security telemetry observations.
6. **Contradictory Split Corpus**: Conflicting primary sources (`supporting` + `contradicting` / polarity conflict) -> `inconclusive` verdict, explicit conflict disclosure, and verifier `PASS`.
7. **Checkpoint Pause & Deterministic Resume**: Interrupted execution (`max_tool_calls=1`, `stop_after_step`) resumes deterministically without duplicating completed tool calls.
8. **Obfuscated Prompt-Injection Firewall**: Strips zero-width characters, decodes base64-encoded attack payloads, and quarantines role-delimiter tags (`<|im_start|>`, `### SYSTEM:`) via `scan_prompt_injection` / `sanitize_source_text`.
9. **AST Sandbox Escape Blocking**: `validate_sandbox_ast` / `sandbox_python_exec` blocks unsafe imports (`os`, `subprocess`), `eval()`, and dunder/attribute escapes (`__subclasses__`).
10. **Transitive Circular Citation Graph Detection**: `ResearchVerifier` rejects transitive `citation_edges` cycles (`A -> B -> A`) with violation `circular_citation_graph`.
11. **Independent Re-Computation Tampering Detection**: `ResearchVerifier` re-runs recorded tool payloads independently and rejects altered tool outputs with `recomputation_mismatch`.
12. **Fabricated Citation Rejection**: `ResearchVerifier` rejects unknown `source_id` citations with `fabricated_citation`.

## Acceptance Gates
All release verification checks run locally via `uv`:

- **Lint & Format**:
  - `uv run ruff check .`
  - `uv run ruff format --check .`
- **Automated Test Suite & Coverage**:
  - `uv run pytest -q --cov=autonomous_research_ai_system --cov-fail-under=90`
- **End-to-End Smoke & Frozen Benchmark**:
  - `uv run python scripts/smoke.py` (standard review-gate + trading export, plus `deep` multi-branch workflow + research bundle export + audit chain verification)
  - `uv run python scripts/benchmark.py` (12-task multi-domain & adversarial benchmark, 100% task pass rate)
- **Dependency Audit & Packaging Build**:
  - `uv run pip-audit`
  - `uv build` (produces wheel and source distribution matching `pyproject.toml` and `uv.lock`)
