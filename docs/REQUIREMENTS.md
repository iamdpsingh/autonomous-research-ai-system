# Autonomous Research AI System — full-project requirements

Status (`v1.0.0`): Core v1.0.0 architecture and interfaces are implemented — including pluggable reasoning providers (`DeterministicResearchProvider` offline default and `OpenAICompatibleProvider`), topological-wave DAG planning (`standard` and `deep`/`multi_branch` profiles plus `build_adaptive_followup_step`), multi-format workspace parsing and hybrid BM25 + TF-IDF retrieval with claim/contradiction/cycle graphs, 14 allowlisted domain/statistical tools with an AST-validated subprocess Python sandbox, independent re-execution verification, SQLite schema v2 with atomic v1 → v2 migration and restore safety, RBAC token rotation, SSE event streaming, metrics, an offline-capable Web Research Workbench UI, and extended CLI.

**External Prerequisites & Scope Limits**:
- **Offline/Deterministic Default**: Out of the box, the system operates standalone and offline using `DeterministicResearchProvider` and local workspace/inline datasets without external LLM API keys.
- **Optional External Services**: Live LLM reasoning requires configuring an external OpenAI-compatible endpoint (`RESEARCH_LLM_PROVIDER=openai`, `RESEARCH_LLM_BASE_URL`, `RESEARCH_LLM_API_KEY`); in offline CI/tests, `OpenAICompatibleProvider` behavior (JSON mode, retries, secret scrubbing, fallback) is verified via `httpx.MockTransport`. Remote retrieval via `HTTPProvenanceSourceAdapter` requires a running Project 82 (`advanced-rag-system`) HTTPS endpoint and explicit host allowlisting.
- **Operational Scope**: No live trading, public multi-tenant service deployment, or unapproved external side effects are authorized by this repository. Release sign-off requires running the acceptance gates documented in [EVALUATION.md](EVALUATION.md) on the target commit.

## Product capability


The standalone research product must turn a scoped question into a traceable research plan, source acquisition, explicit hypotheses, bounded experimental/tool execution, analysis, independent verification and reproducible evidence-linked findings. Include resumable research jobs, budgets/deadlines, permitted tools/capabilities, review checkpoints and reporting of uncertainty, negative results and limitations.

Test source authenticity/support, contradictory and circular evidence, fabricated citations/results, hypothesis-to-experiment traceability, reproducibility and evaluator independence. Verify execution isolation, filesystem/network/tool boundaries, cancellation, quota enforcement, failed/stalled tools or agents, checkpoint recovery and required review. Evaluate research quality and completion against independent tasks and rubrics rather than only generated text or successful orchestration. Support claims for scientific, financial, cybersecurity or software domains require corresponding implemented workflows and evaluation evidence; the listed applications are not blanket certifications.

Candidate reuse: 67 experiments, 74 orchestration, 75/76 IAM/audit and optional 82 retrieval once built. Define contracts between 81's trading-specific loop and 83's general research workflow instead of duplicating functionality or assuming an integration.

## Shared release acceptance


Each project needs its own supported product scope, usable end-to-end interfaces, installation and operation path, persistent state where applicable, documented contracts, examples and independent acceptance evidence. A library/CLI skeleton, canned demo, untrained model, thin orchestration wrapper, or the original components' bounded local v0.1 gates alone cannot establish full-project completion. Prototype milestones must remain explicitly partial.

Before calling a project complete, record the agreed product/release requirements and demonstrate every required capability. Include:

- Independently reproducible installation, pinned dependencies/configuration, usable user/admin and integration interfaces appropriate to the product, and end-to-end workflows using declared supported sources/models/tools. Record external service prerequisites and mock/synthetic limits.
- Versioned data/model/index/experiment state, migrations, idempotency/checkpoint/retry behavior, defined failure handling and tested recovery/backup/restore or rollback where applicable.
- Identity and resource permissions, secrets handling, isolation and least-privilege tool/data access, malicious input/prompt-injection handling, audit trails and model/provider/data licensing records.
- Independent functional, model-quality and adversarial evaluations, frozen versioned evaluation sets and baselines, explicit acceptance thresholds, regression suites, repeatable CI and real compatible integration tests. Passing software assertions alone is not an empirical-quality result.
- Measured latency/throughput/cost/resource limits under declared workloads, health/telemetry, failure and recovery drills, operational runbooks, release notes and a reproducible deployment path in an agreed test environment. Do not infer production readiness at an untested scale or topology.
- User/developer documentation, supported/deferred features, source/evidence-linked reports and the exact tested commit. Record the verified public repository URL and completion evidence centrally only when available.

A suitable user interface may be a web application, CLI, API/SDK, or combination selected from real user workflows. This scope update does not silently select a stack or authorize live trading, public service deployment, third-party messaging, production credentials or arbitrary external actions. Those remain separately scoped operational actions.

## Bootstrap resource and reproducibility contract

Use a numeric vector or two independent groups with 2–100,000 finite observations each, absolute magnitude at most 1e100, an unsigned 64-bit integer seed and 20–10,000 integer resamples. Resamples times combined observations must fit 10 million draws per sampling phase. Invalid inputs fail before sampling. Reduce the resample count or choose a smaller documented cohort if over budget. No observations are silently discarded.

Sampling uses batches of up to 65,536 indices or one complete row when larger. Treatment draws precede control draws to preserve seeded results. The single-vector null uses sign flips and assumes symmetry. Group permutation assumes exchangeability. Serial dependence requires a separate time-series method. Run `uv run --locked pytest tests/test_bootstrap_bounds.py` to compare both paths against full-array references.

## Complete reports and negative evidence

A candidate report must represent each stored hypothesis exactly once. Omissions, duplicates, unknown hypotheses, nonfinite or malformed effect sizes, and absent uncertainty disclosures prevent verification. The requirement to disclose negative or uncertain results is derived from stored research findings and source contradictions. It remains in force even if the report omits the relevant hypothesis. Strict finite comparison also applies to independently recomputed effect sizes and p-values.

Run `RESEARCH_LLM_PROVIDER=deterministic uv run --locked pytest tests/test_report_completeness.py` for omission and malformed report cases. Run `RESEARCH_LLM_PROVIDER=deterministic uv run --locked python scripts/benchmark.py` for the existing frozen 12-task software benchmark. These cases validate report structure and traceability, while empirical evaluation on independent research corpora remains a separate requirement.
