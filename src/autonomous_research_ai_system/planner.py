"""Traceable research DAG planner and falsifiable hypothesis specification."""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from .models import DeterministicResearchProvider, ResearchModelProvider, _normalize_domain
from .security import ResearchError

SUPPORTED_WORKFLOW_PROFILES: frozenset[str] = frozenset(
    {
        "standard",
        "deep",
        "multi_branch",
        "quant_finance",
        "scientific",
        "software_engineering",
        "cybersecurity",
    }
)


@dataclass(frozen=True)
class PlanStep:
    """Single step node within a validated research execution DAG."""

    step_id: str
    step_index: int
    kind: str
    description: str
    depends_on: tuple[str, ...] = ()
    tool_name: str | None = None
    branch_id: str = "main"
    parallel_group: str | None = None
    timeout_seconds: float = 30.0
    max_retries: int = 1
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "step_index": self.step_index,
            "kind": self.kind,
            "description": self.description,
            "depends_on": list(self.depends_on),
            "tool_name": self.tool_name,
            "branch_id": self.branch_id,
            "parallel_group": self.parallel_group,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class HypothesisSpec:
    """Falsifiable hypothesis specification with statistical acceptance bounds."""

    hypothesis_id: str
    statement: str
    null_hypothesis: str
    metric: str
    threshold: float
    min_samples: int
    domain: str = "general"
    target_tool: str | None = None
    correction_group: str = "primary"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResearchPlan:
    """Complete research plan containing an acyclic step DAG and hypothesis specs."""

    plan_id: str
    question: str
    domain: str
    steps: tuple[PlanStep, ...]
    hypotheses: tuple[HypothesisSpec, ...]
    sub_questions: tuple[str, ...] = ()
    workflow_profile: str = "standard"

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "question": self.question,
            "domain": self.domain,
            "steps": [s.to_dict() for s in self.steps],
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "sub_questions": list(self.sub_questions),
            "workflow_profile": self.workflow_profile,
        }


def validate_dag(steps: Sequence[PlanStep]) -> None:
    """Validate unique step IDs, resolved dependencies, and acyclicity via Kahn's algorithm."""
    step_map: dict[str, PlanStep] = {}
    for step in steps:
        if step.step_id in step_map:
            raise ResearchError(f"Duplicate step_id in research plan: {step.step_id}")
        step_map[step.step_id] = step

    in_degree: dict[str, int] = {}
    dependents: dict[str, list[str]] = {step.step_id: [] for step in steps}

    for step in steps:
        unique_deps = tuple(dict.fromkeys(step.depends_on))
        for dep in unique_deps:
            if dep not in step_map:
                raise ResearchError(f"Plan step {step.step_id} has unresolved dependency {dep}")
            if dep == step.step_id:
                raise ResearchError(f"Cycle detected in research plan: self-dependency on {dep}")
            dependents[dep].append(step.step_id)
        in_degree[step.step_id] = len(unique_deps)

    queue: deque[str] = deque(step.step_id for step in steps if in_degree[step.step_id] == 0)
    visited = 0
    while queue:
        current = queue.popleft()
        visited += 1
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if visited != len(steps):
        cycle_nodes = [step.step_id for step in steps if in_degree[step.step_id] > 0]
        raise ResearchError(
            f"Cycle detected in research plan DAG involving: {', '.join(cycle_nodes)}"
        )


def topological_waves(steps: Sequence[PlanStep]) -> list[list[PlanStep]]:
    """Group DAG steps into parallelizable execution waves in deterministic order."""
    validate_dag(steps)
    if not steps:
        return []

    order_key: dict[str, tuple[int, int]] = {
        step.step_id: (step.step_index, idx) for idx, step in enumerate(steps)
    }
    step_map: dict[str, PlanStep] = {step.step_id: step for step in steps}
    in_degree: dict[str, int] = {}
    dependents: dict[str, list[str]] = {step.step_id: [] for step in steps}

    for step in steps:
        unique_deps = tuple(dict.fromkeys(step.depends_on))
        in_degree[step.step_id] = len(unique_deps)
        for dep in unique_deps:
            dependents[dep].append(step.step_id)

    current_wave_ids = sorted(
        (sid for sid, deg in in_degree.items() if deg == 0),
        key=lambda sid: order_key[sid],
    )
    waves: list[list[PlanStep]] = []

    while current_wave_ids:
        waves.append([step_map[sid] for sid in current_wave_ids])
        next_wave_ids: list[str] = []
        for sid in current_wave_ids:
            for nxt in dependents[sid]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    next_wave_ids.append(nxt)
        current_wave_ids = sorted(next_wave_ids, key=lambda sid: order_key[sid])

    return waves


def _build_hypothesis_specs(
    question: str,
    domain: str,
    custom_hypotheses: list[dict[str, Any]] | None,
    raw_generated: list[dict[str, Any]] | None = None,
) -> tuple[HypothesisSpec, ...]:
    specs: list[HypothesisSpec] = []
    source_items = custom_hypotheses if custom_hypotheses is not None else raw_generated
    if source_items:
        for idx, item in enumerate(source_items, start=1):
            specs.append(
                HypothesisSpec(
                    hypothesis_id=str(item.get("hypothesis_id") or f"H{idx}"),
                    statement=str(item["statement"]),
                    null_hypothesis=str(item.get("null_hypothesis") or "No measurable difference"),
                    metric=str(item.get("metric") or "effect_size"),
                    threshold=float(item.get("threshold", 0.0)),
                    min_samples=max(5, int(item.get("min_samples", 20))),
                    domain=str(item.get("domain") or domain),
                    target_tool=(
                        str(item["target_tool"]) if item.get("target_tool") is not None else None
                    ),
                    correction_group=str(item.get("correction_group") or "primary"),
                )
            )
    else:
        specs.append(
            HypothesisSpec(
                hypothesis_id="H1",
                statement=f"Empirical evidence supports positive net effect for: {question}",
                null_hypothesis="Mean strategy/treatment effect minus baseline is <= 0",
                metric="effect_size",
                threshold=0.0,
                min_samples=20,
                domain=domain,
                correction_group="primary",
            )
        )
    return tuple(specs)


def _robustness_tool_for_domain(domain: str, primary_tool: str, secondary: list[str]) -> str:
    preferred_by_domain = {
        "quant_finance": "walk_forward_backtest",
        "scientific": "mann_whitney_u",
        "software_engineering": "bootstrap_ci",
        "cybersecurity": "mann_whitney_u",
        "general": "bootstrap_ci",
    }
    norm = _normalize_domain(domain)
    candidate = preferred_by_domain.get(norm, "bootstrap_ci")
    if candidate != primary_tool:
        return candidate
    for tool in secondary:
        if tool not in {primary_tool, "multiple_testing_correction"}:
            return tool
    return "bootstrap_ci"


def _build_standard_steps(primary_tool: str) -> tuple[PlanStep, ...]:
    return (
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


def _build_multi_branch_steps(
    domain: str,
    primary_tool: str,
    secondary_tools: list[str],
    sub_questions: tuple[str, ...],
) -> tuple[PlanStep, ...]:
    robustness_tool = _robustness_tool_for_domain(domain, primary_tool, secondary_tools)
    return (
        PlanStep(
            step_id="step_1_acquire_sources",
            step_index=0,
            kind="acquire_sources",
            description="Validate, sanitize, chunk, and provenance-hash registered sources",
            depends_on=(),
            branch_id="main",
            params={"sub_questions": list(sub_questions)},
        ),
        PlanStep(
            step_id="step_2_register_hypotheses",
            step_index=1,
            kind="formulate_hypotheses",
            description="Lock multi-branch falsifiable hypotheses, sample floors, and corrections",
            depends_on=("step_1_acquire_sources",),
            branch_id="main",
        ),
        PlanStep(
            step_id="step_3a_primary_experiment",
            step_index=2,
            kind="run_experiments",
            description=f"Run primary statistical evaluation ({primary_tool})",
            depends_on=("step_2_register_hypotheses",),
            tool_name=primary_tool,
            branch_id="primary_stats",
            parallel_group="experiment_branches",
            params={"role": "primary", "domain": domain},
        ),
        PlanStep(
            step_id="step_3b_robustness_check",
            step_index=3,
            kind="run_experiments",
            description=f"Run independent robustness/resampling branch ({robustness_tool})",
            depends_on=("step_2_register_hypotheses",),
            tool_name=robustness_tool,
            branch_id="robustness",
            parallel_group="experiment_branches",
            params={"role": "robustness", "domain": domain},
        ),
        PlanStep(
            step_id="step_3c_multiple_testing",
            step_index=4,
            kind="run_experiments",
            description="Apply Benjamini-Hochberg FDR & Bonferroni multiple-testing control",
            depends_on=("step_2_register_hypotheses",),
            tool_name="multiple_testing_correction",
            branch_id="multiple_testing",
            parallel_group="experiment_branches",
            params={"role": "fdr_control", "domain": domain},
        ),
        PlanStep(
            step_id="step_3d_claim_contradiction_scan",
            step_index=5,
            kind="claim_analysis",
            description="Synthesize claim polarity graph and surface contradicting evidence",
            depends_on=("step_2_register_hypotheses",),
            tool_name=None,
            branch_id="claim_graph",
            parallel_group="experiment_branches",
            params={"role": "contradiction_scan", "domain": domain},
        ),
        PlanStep(
            step_id="step_4_analyze_evidence",
            step_index=6,
            kind="analyze_evidence",
            description="Converge parallel branches, confidence bounds, and negative disclosures",
            depends_on=(
                "step_3a_primary_experiment",
                "step_3b_robustness_check",
                "step_3c_multiple_testing",
                "step_3d_claim_contradiction_scan",
            ),
            branch_id="main",
        ),
        PlanStep(
            step_id="step_5_review_gate",
            step_index=7,
            kind="review_gate",
            description="Pause for human reviewer sign-off when require_review is enabled",
            depends_on=("step_4_analyze_evidence",),
            branch_id="main",
        ),
        PlanStep(
            step_id="step_6_independent_verify",
            step_index=8,
            kind="independent_verify",
            description="Run independent provenance, citation, and numeric verification gate",
            depends_on=("step_5_review_gate",),
            branch_id="main",
        ),
    )


def build_research_plan(
    question: str,
    domain: str = "quant_finance",
    custom_hypotheses: list[dict[str, Any]] | None = None,
    primary_tool: str = "two_sample_ttest",
    workflow_profile: str = "standard",
    provider: ResearchModelProvider | None = None,
) -> ResearchPlan:
    """Create a validated DAG plan and explicit falsifiable hypotheses for a scoped question."""
    q = question.strip()
    if len(q) < 10 or len(q) > 500:
        raise ResearchError("Research question must be between 10 and 500 characters")
    d = domain.strip() or "general"
    profile = workflow_profile.strip().lower() or "standard"
    if profile not in SUPPORTED_WORKFLOW_PROFILES:
        raise ResearchError(f"Unsupported workflow_profile: {workflow_profile}")

    active_provider: ResearchModelProvider = provider or DeterministicResearchProvider()

    decomp = active_provider.generate_structured(
        task_type="decompose_question",
        system_prompt="Decompose the research question into verifiable sub-questions.",
        user_prompt=q,
        context={"domain": d, "question": q},
    )
    raw_sub = decomp.content.get("sub_questions") or []
    sub_questions = tuple(str(sq).strip() for sq in raw_sub if str(sq).strip())

    if profile == "standard":
        steps = _build_standard_steps(primary_tool=primary_tool)
        specs = _build_hypothesis_specs(
            question=q,
            domain=d,
            custom_hypotheses=custom_hypotheses,
            raw_generated=None,
        )
    else:
        effective_domain = (
            profile
            if profile in {"quant_finance", "scientific", "software_engineering", "cybersecurity"}
            else d
        )
        tool_resp = active_provider.generate_structured(
            task_type="select_tools",
            system_prompt="Select primary and complementary statistical tools for this domain.",
            user_prompt=q,
            context={
                "domain": effective_domain,
                "question": q,
                "primary_tool": primary_tool if primary_tool != "two_sample_ttest" else None,
            },
        )
        selected_primary = str(tool_resp.content.get("primary_tool") or primary_tool)
        secondary_tools = [str(t) for t in tool_resp.content.get("secondary_tools") or []]

        generated_hyps: list[dict[str, Any]] | None = None
        if custom_hypotheses is None:
            hyp_resp = active_provider.generate_structured(
                task_type="formulate_hypotheses",
                system_prompt="Formulate falsifiable empirical hypotheses.",
                user_prompt=q,
                context={
                    "domain": effective_domain,
                    "question": q,
                    "primary_tool": selected_primary,
                },
            )
            raw_hyps = hyp_resp.content.get("hypotheses")
            if isinstance(raw_hyps, list) and raw_hyps:
                generated_hyps = raw_hyps

        specs = _build_hypothesis_specs(
            question=q,
            domain=d,
            custom_hypotheses=custom_hypotheses,
            raw_generated=generated_hyps,
        )
        steps = _build_multi_branch_steps(
            domain=effective_domain,
            primary_tool=selected_primary,
            secondary_tools=secondary_tools,
            sub_questions=sub_questions,
        )

    validate_dag(steps)
    plan_id = hashlib.sha256(f"{d}|{profile}|{q}|{len(specs)}".encode()).hexdigest()[:16]
    return ResearchPlan(
        plan_id=plan_id,
        question=q,
        domain=d,
        steps=steps,
        hypotheses=specs,
        sub_questions=sub_questions,
        workflow_profile=profile,
    )


def build_adaptive_followup_step(
    plan: ResearchPlan,
    failed_hypothesis: HypothesisSpec | dict[str, Any],
    tool_output: dict[str, Any] | None = None,
    step_index: int | None = None,
    after_step_id: str = "step_4_analyze_evidence",
    provider: ResearchModelProvider | None = None,
) -> PlanStep:
    """Create an adaptive follow-up experiment step when an initial hypothesis is falsified."""
    hyp_dict = (
        failed_hypothesis.to_dict()
        if isinstance(failed_hypothesis, HypothesisSpec)
        else dict(failed_hypothesis)
    )
    active_provider: ResearchModelProvider = provider or DeterministicResearchProvider()
    resp = active_provider.generate_structured(
        task_type="refine_hypothesis",
        system_prompt=(
            "Propose a falsifiable follow-up refinement after negative or falsified results."
        ),
        user_prompt=plan.question,
        context={
            "domain": plan.domain,
            "question": plan.question,
            "previous_hypothesis": hyp_dict,
            "tool_output": dict(tool_output or {}),
            "failure_reason": (tool_output or {}).get("verdict", "falsified"),
        },
    )

    refined_hyp = dict(resp.content.get("refined_hypothesis") or {})
    recommended_tool = str(
        resp.content.get("recommended_tool") or refined_hyp.get("target_tool") or "bootstrap_ci"
    )
    rationale = str(resp.content.get("rationale") or "Adaptive hypothesis refinement follow-up.")

    existing_ids = {s.step_id for s in plan.steps}
    base_slug = str(hyp_dict.get("hypothesis_id") or "h1").lower()
    candidate_id = f"step_followup_{base_slug}"
    suffix = 1
    while candidate_id in existing_ids:
        suffix += 1
        candidate_id = f"step_followup_{base_slug}_{suffix}"

    if after_step_id in existing_ids:
        deps = (after_step_id,)
    elif plan.steps:
        deps = (plan.steps[-1].step_id,)
    else:
        deps = ()

    return PlanStep(
        step_id=candidate_id,
        step_index=step_index if step_index is not None else len(plan.steps),
        kind="adaptive_followup",
        description=f"Adaptive follow-up for {hyp_dict.get('hypothesis_id', 'H1')}: {rationale}",
        depends_on=deps,
        tool_name=recommended_tool,
        branch_id="adaptive_refinement",
        params={
            "parent_hypothesis_id": hyp_dict.get("hypothesis_id"),
            "refined_hypothesis": refined_hyp,
            "rationale": rationale,
            "previous_tool_output": dict(tool_output or {}),
        },
    )
