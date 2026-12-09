# Autonomous Research AI System

Component/project **83** of the financial platform — a standalone, verifiable autonomous research system (`v1.0.0`) with pluggable reasoning providers, topological-wave DAG planning, hybrid BM25 + TF-IDF evidence retrieval, 14 allowlisted statistical and domain tools (including an AST-validated Python subprocess sandbox), checkpoint recovery, human review gates, negative-result transparency, and independent re-execution verification.

[Specification](docs/SPECIFICATION.md) · [Evaluation](docs/EVALUATION.md) · [Runbook](docs/RUNBOOK.md) · [Requirements](docs/REQUIREMENTS.md) · [Central registry](https://github.com/iamdpsingh/financial-platform-context/blob/main/COMPONENT_REGISTRY.md)

## Key Capabilities (v1.0.0)

- **Multi-Domain Research Workflows**: Supports `quant_finance`, `scientific`, `software_engineering`, `cybersecurity`, and `general` domains across `standard` (6-step) and `deep` / `multi_branch` parallel topological-wave DAG profiles, plus adaptive follow-up refinement (`build_adaptive_followup_step`).
- **Pluggable Reasoning Layer**: Zero-network `DeterministicResearchProvider` (default offline mode) and `OpenAICompatibleProvider` with JSON mode, retries with backoff, `[REDACTED]` secret scrubbing, token/cost telemetry, and optional deterministic fallback.
- **Hybrid Evidence & Provenance Graph**: Multi-format workspace parsing (`.json`, `.jsonl`, `.csv`, `.md`, `.txt`), SHA-256 provenance chunking, hybrid BM25 + TF-IDF cosine retrieval (`HybridRetriever`), directional claim extraction, contradiction detection, and elementary citation-cycle detection.
- **14 Allowlisted Tools & Isolated Python Sandbox**: Includes `walk_forward_backtest`, `bootstrap_ci`, `multiple_testing_correction`, `mann_whitney_u`, `anova_oneway`, `meta_analysis_pool`, `latency_percentile_eval`, `anomaly_zscore_scan`, core statistical tests, and `sandbox_python_exec` (AST-validated `python -I` subprocess with `RLIMIT_CPU`/`RLIMIT_AS` and 5s timeout).
- **Independent Verification & Hardened Security**: `ResearchVerifier` independently audits citations, transitive citation graphs, sample-size floors, negative-result/uncertainty disclosures, and re-executes tools (`atol=1e-6`). Backed by SQLite schema `user_version=2` (with atomic v1 → v2 migration), `0600` file permissions, HMAC-SHA256 chained `audit_log`, RBAC tokens with rotation (`POST /auth/rotate`), SSRF/path-escape guards, and obfuscated prompt-injection quarantine.
- **Workbench UI, Streaming API & CLI**: Built-in offline-capable Web Research Workbench UI (`http://127.0.0.1:8083/`), FastAPI SSE event streaming (`/jobs/{job_id}/events`), Prometheus/JSON metrics (`/metrics`), and full `research-ai` CLI.

---

## 1. Setup & Installation

**Prerequisites:** Python `>=3.12` and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install locked dependencies into .venv
uv sync --locked

# 2. Create workspace & data directories
mkdir -p ./data ./corpus

# 3. Initialize private SQLite DB (0600), HMAC audit key, and RBAC tokens
uv run research-ai init --root ./data
```

> **Important:** `research-ai init` prints four role tokens (`admin`, `reviewer`, `researcher`, `viewer`) once as JSON and stores only their SHA-256 hashes in `./data/auth.json`. Copy those tokens to test the Web UI or HTTP API. (If you ever need a fresh token, run `POST /auth/rotate` with your `admin` token, or delete `./data/auth.json` in a test environment and re-run `init`.)

---

## 2. Quick Verification (Tests & Benchmarks)

Run the full acceptance suite to verify everything locally:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q --cov=autonomous_research_ai_system --cov-fail-under=90
uv run python scripts/smoke.py
uv run python scripts/benchmark.py
uv run pip-audit
uv build
```

---

## 3. Running & Testing the System

### Option A: Web Research Workbench UI (Recommended for Interactive Testing)

1. Start the local server:
   ```bash
   uv run research-ai serve --root ./data --workspace ./corpus --host 127.0.0.1 --port 8083
   ```
2. Open **`http://127.0.0.1:8083/`** in your browser.
3. Paste the **`researcher`** (or **`admin`**) token from `research-ai init` into the Bearer Token box and click **Connect**.
4. Submit a test job directly from the form:
   - **Question:** `Does cross-sectional value factor deliver positive alpha out of sample?`
   - **Domain:** `quant_finance` · **Profile:** `deep` · **Primary Tool:** `two_sample_ttest`
   - **Inline Source JSON** (paste into the inline source field, or drop a file into `./corpus` and enter its filename):
     ```json
     [
       {
         "title": "value_alpha.json",
         "stance": "supporting",
         "content": "Out-of-sample quintile spread series.",
         "dataset": {
           "treatment": [0.021, 0.022, 0.023, 0.024, 0.025, 0.021, 0.022, 0.023, 0.024, 0.025, 0.021, 0.022, 0.023, 0.024, 0.025, 0.021, 0.022, 0.023, 0.024, 0.025],
           "control": [0.003, 0.004, 0.005, 0.006, 0.003, 0.004, 0.005, 0.006, 0.003, 0.004, 0.005, 0.006, 0.003, 0.004, 0.005, 0.006, 0.003, 0.004, 0.005, 0.006]
         }
       }
     ]
     ```
5. Click **Submit & Run** to watch the topological DAG wave steps, SSE event log, hypothesis verdict card (`supported` / `falsified` / `inconclusive`), 95% confidence interval, citation provenance table, and independent verification scorecard.
6. **Test Human Review Gates:** Check **Require Review** when submitting. The job pauses at `awaiting_review`. Switch to the **`reviewer`** token, click **Approve**, then **Run** to resume from the checkpoint and complete verification.

### Option B: CLI End-to-End Workflow

Create a sample dataset in `./corpus/factor_study.json`:

```bash
cat <<'EOF' > ./corpus/factor_study.json
{
  "content": "Out-of-sample earnings drift returns versus control benchmark.",
  "stance": "supporting",
  "dataset": {
    "treatment": [0.018, 0.021, 0.019, 0.022, 0.020, 0.017, 0.023, 0.021, 0.019, 0.022, 0.018, 0.020, 0.021, 0.019, 0.022, 0.018, 0.021, 0.020, 0.022, 0.019],
    "control": [0.002, 0.003, 0.001, 0.004, 0.002, 0.003, 0.002, 0.001, 0.003, 0.002, 0.002, 0.003, 0.001, 0.004, 0.002, 0.003, 0.002, 0.001, 0.003, 0.002]
  }
}
EOF
```

Submit, run, inspect, export, and verify the HMAC audit chain:

```bash
# Submit a deep multi-branch job (note the returned job_id)
uv run research-ai submit \
  --root ./data \
  --workspace ./corpus \
  --question "Does post-earnings drift beat baseline returns out of sample?" \
  --domain quant_finance \
  --profile deep \
  --source factor_study.json

# Run the job (replace <JOB_ID> with the job_id printed above)
uv run research-ai run --root ./data --workspace ./corpus --job-id <JOB_ID>

# Inspect full status, hypotheses, telemetry, and verification scorecard
uv run research-ai status --root ./data --workspace ./corpus --job-id <JOB_ID>

# List recent jobs
uv run research-ai jobs --root ./data

# Export reproducible research bundle (or --format trading for Project 81)
uv run research-ai export --root ./data --job-id <JOB_ID> --format bundle

# Backup, restore drill, and HMAC audit verification
uv run research-ai backup --root ./data --dest ./backups/latest
uv run research-ai restore --root ./data --backup ./backups/latest
uv run research-ai audit-verify --root ./data
```

### Option C: HTTP API (`curl`)

With `research-ai serve` running on port `8083`:

```bash
export TOKEN="<paste researcher token>"

# Health check (public)
curl -s http://127.0.0.1:8083/health | python3 -m json.tool

# List allowlisted tools & schemas
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8083/tools | python3 -m json.tool

# Submit and run a job
JOB_ID=$(curl -s -X POST http://127.0.0.1:8083/jobs \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Does candidate service reduce tail latency versus baseline?",
    "domain": "software_engineering",
    "primary_tool": "latency_percentile_eval",
    "inline_sources": [{
      "title": "latency_run.json",
      "stance": "supporting",
      "content": "Paired benchmark latency samples in ms.",
      "dataset": {
        "baseline_ms": [82, 85, 90, 88, 95, 110, 84, 87, 92, 120, 86, 89, 91, 94, 115, 83, 88, 90, 93, 105],
        "candidate_ms": [41, 43, 44, 42, 46, 50, 42, 43, 45, 52, 41, 44, 43, 45, 49, 42, 44, 43, 46, 48]
      }
    }]
  }' | python3 -c "import sys,json; print(json.load(sys.stdin)['job_id'])")

curl -s -X POST "http://127.0.0.1:8083/jobs/$JOB_ID/run" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -d '{}' | python3 -m json.tool

# Stream SSE events and inspect metrics
curl -s -N -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:8083/jobs/$JOB_ID/events"
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8083/metrics | python3 -m json.tool
```

### Option D: Python SDK & Optional Live LLM Mode

```python
from autonomous_research_ai_system import (
    ResearchBudget,
    ResearchDatabase,
    ResearchOrchestrator,
    build_model_provider,
)

db = ResearchDatabase("./data")

# Default deterministic offline provider; set provider="openai" (or RESEARCH_LLM_PROVIDER=openai)
# with base_url/api_key/model to use an OpenAI-compatible reasoning endpoint.
provider = build_model_provider("deterministic")

orch = ResearchOrchestrator(db, workspace_root="./corpus", model_provider=provider)
job = orch.submit_job(
    question="Does earnings-drift momentum outperform a random walk out of sample?",
    domain="quant_finance",
    workflow_profile="deep",
    source_paths=["factor_study.json"],
    budget=ResearchBudget(
        max_steps=12,
        max_tool_calls=6,
        max_wall_seconds=30.0,
        max_tokens=100_000,
        max_cost_usd=1.0,
    ),
)
report = orch.run_job(job.job_id, actor="researcher")
print(report["verification"]["passed"], report["hypotheses"])
```

To test with a **live OpenAI-compatible LLM endpoint** (OpenAI, Ollama, vLLM, etc.), set environment variables or construct `OpenAICompatibleProvider` directly:

```bash
export RESEARCH_LLM_PROVIDER=openai
export RESEARCH_LLM_BASE_URL=https://api.openai.com/v1
export RESEARCH_LLM_API_KEY=sk-...
export RESEARCH_LLM_MODEL=gpt-4o-mini
```

```python
from autonomous_research_ai_system import OpenAICompatibleProvider

provider = OpenAICompatibleProvider(
    base_url="https://api.openai.com/v1",
    api_key="sk-...",
    model="gpt-4o-mini",
    fallback_to_deterministic=True,
)
```

---

## 4. How the Pipeline Works

1. **Source Acquisition & Security Isolation (`security.py`, `retrieval.py`)**: Resolves workspace paths strictly inside `workspace_root` (blocking traversal, symlinks, and oversized files), enforces HTTPS/SSRF allowlists on remote sources, quarantines prompt-injection lines (including zero-width, base64, and role-tag attacks), computes SHA-256 provenance digests, chunks text, and extracts directional claims + citation edges.
2. **DAG Planning (`planner.py`, `models.py`)**: Builds a cycle-checked DAG (`standard` 6-step or `deep` parallel multi-branch) with explicit falsifiable hypotheses ($H_i$), null hypotheses, thresholds, and sample-size floors.
3. **Resumable Wave Execution (`executor.py`, `tools.py`)**: Executes topological waves with `ThreadPoolExecutor`, adapts source datasets to any of the 14 allowlisted tools (or `sandbox_python_exec`), enforces step/tool/token/cost/wall-clock budgets, persists SQLite checkpoints after every step, and pauses at `awaiting_review` when `require_review=True`.
4. **Independent Verification Gate (`verifier.py`)**: Outside the executor, verifies every cited `source_id` + SHA-256 digest, checks `citation_edges` for cycles, independently re-executes recorded tool payloads (`atol=1e-6`), checks sample floors/CIs, and rejects any report that conceals falsified or contradicting evidence.

## Owner and License

Owned and maintained by **Dhruv Pratap Singh**. [GitHub](https://github.com/iamdpsingh) · [LinkedIn](https://in.linkedin.com/in/dhruvpratapsingh30) · [Portfolio](https://iamdpsingh.vercel.app/).

[MIT License](LICENSE). Profile attribution adds no restrictions to the MIT terms. Third-party dependencies, datasets and examples retain their own terms.

## Audit key recovery

Create each backup in a new private directory. Reusing a destination or redirecting it through a symlink fails. Store backups securely because they include the audit key. A partial backup directory after an interruption should be set aside and a fresh destination used.

The database and its original 32-byte key must stay together. If either is missing, stop the service and recover the original pair from trusted storage. Keep the key private (0600). Never substitute a newly generated key. An open session rejects key changes. Reopen and verify the audit chain after recovery. This check cannot authenticate a replacement database and key supplied together by a compromised host.

Run `uv run --locked pytest tests/test_key_integrity.py tests/test_restore_regressions.py` for key-loss, permissions, overwrite and recovery checks.
