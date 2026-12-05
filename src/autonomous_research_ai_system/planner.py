"""Traceable research DAG planner and falsifiable hypothesis specification."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

from .security import ResearchError


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    step_index: int
    kind: str
    description: str
    depends_on: tuple[str, ...] = ()
    tool_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "step_index": self.step_index,
            "kind": self.kind,
            "description": self.description,
            "depends_on": list(self.depends_on),
            "tool_name": self.tool_name,
        }


@dataclass(frozen=True)
class HypothesisSpec:
    hypothesis_id: str
    statement: str
    null_hypothesis: str
    metric: str
    threshold: float
    min_samples: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResearchPlan:
    plan_id: str
    question: str
    domain: str
    steps: tuple[PlanStep, ...]
    hypotheses: tuple[HypothesisSpec, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "question": self.question,
            "domain": self.domain,
            "steps": [s.to_dict() for s in self.steps],
            "hypotheses": [h.to_dict() for h in self.hypotheses],
        }


def validate_dag(steps: tuple[PlanStep, ...]) -> None:
    """Validate that plan steps form a connected, cycle-free topological order."""
    seen: set[str] = set()
    for step in steps:
        if step.step_id in seen:
            raise ResearchError(f"Duplicate step_id in research plan: {step.step_id}")
        for dep in step.depends_on:
            if dep not in seen:
                raise ResearchError(f"Plan step {step.step_id} has unresolved dependency {dep}")
        seen.add(step.step_id)


def build_research_plan(
    question: str,
    domain: str = "quant_finance",
    custom_hypotheses: list[dict[str, Any]] | None = None,
    primary_tool: str = "two_sample_ttest",
) -> ResearchPlan:
    """Create a validated DAG plan and explicit falsifiable hypotheses for a scoped question."""
    q = question.strip()
    if len(q) < 10 or len(q) > 500:
        raise ResearchError("Research question must be between 10 and 500 characters")
    d = domain.strip() or "general"

    steps = (
        PlanStep(
            step_id="step_1_acquire_sources",
            step_index=0,
            kind="acquire_sources",
            description="Validate, sanitize, and provenance-hash registered sources",
            depends_on=(),
        ),
        PlanStep(
            step_id="step_2_register_hypotheses",
            step_index=1,
            kind="formulate_hypotheses",
            description="Lock falsifiable hypotheses, sample floor, and thresholds",
            depends_on=("step_1_acquire_sources",),
        ),
        PlanStep(
            step_id="step_3_run_experiments",
            step_index=2,
            kind="run_experiments",
            description="Execute allowlisted statistical tools within resource budgets",
            depends_on=("step_2_register_hypotheses",),
            tool_name=primary_tool,
        ),
        PlanStep(
            step_id="step_4_analyze_evidence",
            step_index=3,
            kind="analyze_evidence",
            description="Aggregate effects, confidence bounds, and negative results",
            depends_on=("step_3_run_experiments",),
        ),
        PlanStep(
            step_id="step_5_review_gate",
            step_index=4,
            kind="review_gate",
            description="Pause for human reviewer sign-off when require_review is enabled",
            depends_on=("step_4_analyze_evidence",),
        ),
        PlanStep(
            step_id="step_6_independent_verify",
            step_index=5,
            kind="independent_verify",
            description="Run independent provenance, citation, and numeric verification gate",
            depends_on=("step_5_review_gate",),
        ),
    )
    validate_dag(steps)

    specs: list[HypothesisSpec] = []
    if custom_hypotheses:
        for idx, item in enumerate(custom_hypotheses, start=1):
            specs.append(
                HypothesisSpec(
                    hypothesis_id=str(item.get("hypothesis_id") or f"H{idx}"),
                    statement=str(item["statement"]),
                    null_hypothesis=str(item.get("null_hypothesis") or "No measurable difference"),
                    metric=str(item.get("metric") or "effect_size"),
                    threshold=float(item.get("threshold", 0.0)),
                    min_samples=max(5, int(item.get("min_samples", 20))),
                )
            )
    else:
        specs.append(
            HypothesisSpec(
                hypothesis_id="H1",
                statement=f"Empirical evidence supports positive net effect for: {q}",
                null_hypothesis="Mean strategy/treatment effect minus baseline is <= 0",
                metric="effect_size",
                threshold=0.0,
                min_samples=20,
            )
        )

    plan_id = hashlib.sha256(f"{d}|{q}|{len(specs)}".encode()).hexdigest()[:16]
    return ResearchPlan(
        plan_id=plan_id,
        question=q,
        domain=d,
        steps=steps,
        hypotheses=tuple(specs),
    )
