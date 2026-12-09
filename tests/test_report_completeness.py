"""Independent negative verification cases on a disposable research job."""

import copy

import pytest

from autonomous_research_ai_system import (
    ResearchBudget,
    ResearchDatabase,
    ResearchOrchestrator,
    ResearchVerifier,
)


@pytest.fixture
def completed(tmp_path):
    db = ResearchDatabase(tmp_path / "db")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    engine = ResearchOrchestrator(db, workspace)
    job = engine.submit_job(
        question="Does the treatment difference survive statistical verification?",
        inline_sources=[
            {
                "title": "synthetic",
                "content": "Synthetic effect with a declared test sample.",
                "stance": "supporting",
                "dataset": {
                    "treatment": [0.02 + (i % 4) * 0.001 for i in range(24)],
                    "control": [0.002 + (i % 5) * 0.0001 for i in range(24)],
                },
            }
        ],
        budget=ResearchBudget(max_tool_calls=1),
    )
    report = engine.run_job(job.job_id)
    assert report["status"] == "completed"
    assert ResearchVerifier().verify_report(db, job.job_id, report).passed
    return db, job.job_id, report


@pytest.mark.parametrize(
    ("modification", "violation"),
    [
        ("duplicate", "duplicate_hypothesis:"),
        ("nonfinite", "metric_mismatch:"),
        ("bad_number", "metric_mismatch:"),
        ("missing_uncertainty", "missing_uncertainty_summary"),
    ],
)
def test_verifier_rejects_transparency_and_numeric_failures(completed, modification, violation):
    db, job_id, report = completed
    candidate = copy.deepcopy(report)
    first = candidate["hypotheses"][0]
    if modification == "duplicate":
        candidate["hypotheses"].append(first)
    elif modification == "nonfinite":
        first["effect_size"] = float("nan")
    elif modification == "bad_number":
        first["effect_size"] = {"untrusted": "text"}
    else:
        candidate["uncertainty_summary"] = None
    outcome = ResearchVerifier().verify_report(db, job_id, candidate)
    assert not outcome.passed
    assert any(item.startswith(violation) for item in outcome.violations)


def test_omitted_falsified_hypothesis_still_requires_disclosure(completed):
    db, job_id, report = completed
    with db.transaction() as con:
        con.execute(
            "INSERT INTO hypotheses SELECT 'H-omitted',job_id,statement,null_hypothesis,"
            "metric,threshold,min_samples,'falsified',0.0,p_value,ci_low,ci_high,uncertainty_note,"
            "evidence_source_ids FROM hypotheses WHERE job_id=? LIMIT 1",
            (job_id,),
        )
    report["negative_results_summary"] = None
    outcome = ResearchVerifier().verify_report(db, job_id, report)
    assert not outcome.passed
    assert "omitted_hypothesis:H-omitted" in outcome.violations
    assert "missing_negative_results_disclosure" in outcome.violations
