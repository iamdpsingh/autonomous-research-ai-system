"""End-to-end smoke verification for Project 83 (Autonomous Research AI System)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from autonomous_research_ai_system import (
    ResearchBudget,
    ResearchDatabase,
    ResearchOrchestrator,
    export_hypotheses_for_trading_agent,
    export_research_bundle,
)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        ws = Path(tmp) / "corpus"
        ws.mkdir(parents=True)
        (ws / "factor_study.json").write_text(
            json.dumps(
                {
                    "content": "Out-of-sample drift returns versus benchmark (p=0.001).",
                    "stance": "supporting",
                    "dataset": {
                        "treatment": [0.015 + 0.001 * (i % 5) for i in range(25)],
                        "control": [0.002 + 0.001 * (i % 4) for i in range(25)],
                    },
                }
            ),
            encoding="utf-8",
        )
        (ws / "quant_returns.json").write_text(
            json.dumps(
                {
                    "content": "Walk-forward out-of-sample factor return stream (p=0.002).",
                    "stance": "supporting",
                    "dataset": {
                        "returns": [0.014 + 0.002 * (i % 5) for i in range(34)],
                    },
                }
            ),
            encoding="utf-8",
        )

        db = ResearchDatabase(root)
        orch = ResearchOrchestrator(db, workspace_root=ws)

        # 1. Standard workflow with human review gate + trading agent export
        std_job = orch.submit_job(
            question="Does post-earnings drift beat baseline returns out of sample?",
            domain="quant_finance",
            workflow_profile="standard",
            source_paths=["factor_study.json"],
            budget=ResearchBudget(require_review=True),
            actor="smoke_researcher",
        )
        paused = orch.run_job(std_job.job_id, actor="smoke_researcher")
        assert paused["status"] == "awaiting_review"
        orch.approve_checkpoint(std_job.job_id, actor="smoke_reviewer")
        std_report = orch.run_job(std_job.job_id, actor="smoke_researcher")
        assert std_report["status"] == "completed"
        assert std_report["verification"]["passed"] is True
        exports = export_hypotheses_for_trading_agent(db, std_job.job_id)
        assert exports and exports[0]["verdict"] == "supported"

        # 2. Deep multi-branch DAG workflow + full research bundle export
        deep_job = orch.submit_job(
            question="Does walk-forward factor alpha remain robust under multi-branch FDR checks?",
            domain="quant_finance",
            workflow_profile="deep",
            primary_tool="walk_forward_backtest",
            source_paths=["quant_returns.json"],
            actor="smoke_researcher",
        )
        deep_report = orch.run_job(deep_job.job_id, actor="smoke_researcher")
        assert deep_report["status"] == "completed"
        assert deep_report["workflow_profile"] == "deep"
        assert deep_report["verification"]["passed"] is True
        assert len(deep_report["tool_outputs"]) >= 3

        bundle = export_research_bundle(db, deep_job.job_id)
        assert bundle["bundle_version"] == "1.0.0"
        assert bundle["audit_chain"]["verified"] is True
        assert "| ID | Verdict |" in bundle["markdown_report"]

        ok, count = db.verify_audit_chain()
        assert ok and count >= 5
        print(
            "PASS: Project 83 standard review-gate + trading export AND deep multi-branch "
            f"workflow + bundle export verified (audit={count})"
        )


if __name__ == "__main__":
    main()
