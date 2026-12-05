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
)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        ws = Path(tmp) / "corpus"
        ws.mkdir(parents=True)
        (ws / "factor_study.json").write_text(
            json.dumps(
                {
                    "content": "Out-of-sample drift returns versus benchmark.",
                    "stance": "supporting",
                    "dataset": {
                        "treatment": [0.015 + 0.001 * (i % 5) for i in range(25)],
                        "control": [0.002 + 0.001 * (i % 4) for i in range(25)],
                    },
                }
            ),
            encoding="utf-8",
        )
        db = ResearchDatabase(root)
        orch = ResearchOrchestrator(db, workspace_root=ws)
        job = orch.submit_job(
            question="Does post-earnings drift beat baseline returns out of sample?",
            domain="quant_finance",
            source_paths=["factor_study.json"],
            budget=ResearchBudget(require_review=True),
            actor="smoke_researcher",
        )
        paused = orch.run_job(job.job_id, actor="smoke_researcher")
        assert paused["status"] == "awaiting_review"
        orch.approve_checkpoint(job.job_id, actor="smoke_reviewer")
        report = orch.run_job(job.job_id, actor="smoke_researcher")
        assert report["status"] == "completed"
        assert report["verification"]["passed"] is True
        exports = export_hypotheses_for_trading_agent(db, job.job_id)
        assert exports and exports[0]["verdict"] == "supported"
        ok, count = db.verify_audit_chain()
        assert ok and count >= 3
        print(
            "PASS: Project 83 end-to-end research pipeline, review gate, verification, "
            f"and export (audit={count})"
        )


if __name__ == "__main__":
    main()
