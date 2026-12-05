# Autonomous Research AI System

Component/project **83** of the financial platform — a standalone, verifiable autonomous research system with traceable DAG planning, bounded sandboxed experimentation, checkpoint recovery, human review gates, negative-result transparency, and independent verification.

[Specification](docs/SPECIFICATION.md) · [Evaluation](docs/EVALUATION.md) · [Runbook](docs/RUNBOOK.md) · [Requirements](docs/REQUIREMENTS.md) · [Central registry](https://github.com/iamdpsingh/financial-platform-context/blob/main/COMPONENT_REGISTRY.md)

## Quickstart

```bash
uv sync --locked
uv run research-ai init --root ./data
uv run python scripts/smoke.py
uv run python scripts/benchmark.py
uv run pytest -q --cov=autonomous_research_ai_system --cov-fail-under=90
```

### Python SDK & FastAPI Server

```python
from autonomous_research_ai_system import ResearchDatabase, ResearchOrchestrator, ResearchBudget

db = ResearchDatabase("./data")
orch = ResearchOrchestrator(db, workspace_root="./corpus")
job = orch.submit_job(
    question="Does earnings-drift momentum outperform a random walk out of sample?",
    domain="quant_finance",
    source_paths=["factor_study.json", "macro_notes.md"],
    budget=ResearchBudget(max_steps=8, max_tool_calls=6, max_wall_seconds=30.0),
)
report = orch.run_job(job.job_id, actor="researcher")
print(report.verification.passed, report.hypotheses)
```

Start the FastAPI API:

```bash
RESEARCH_ROOT=./data RESEARCH_WORKSPACE=./corpus uv run uvicorn autonomous_research_ai_system.api:app --host 127.0.0.1 --port 8083
```

## Owner and License

Owned and maintained by **Dhruv Pratap Singh**. [GitHub](https://github.com/iamdpsingh) · [LinkedIn](https://in.linkedin.com/in/dhruvpratapsingh30) · [Portfolio](https://iamdpsingh.vercel.app/).

[MIT License](LICENSE). Profile attribution adds no restrictions to the MIT terms. Third-party dependencies, datasets and examples retain their own terms.
