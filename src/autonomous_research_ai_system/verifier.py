"""Independent verification gate, contract exports, and optional Project 82 source adapter."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from .retrieval import detect_citation_cycles, detect_contradictions
from .security import (
    ResearchDatabase,
    ResearchError,
    _canonical_json,
    sanitize_source_text,
    utc_now_iso,
    validate_remote_url,
)
from .tools import ALLOWED_TOOLS, run_sandboxed_tool


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    rubric_score: float
    citation_integrity: bool
    reproducibility_ok: bool
    transparency_ok: bool
    violations: tuple[str, ...]
    checked_citations: int
    statistical_rigor_ok: bool = True
    provenance_graph_ok: bool = True
    recomputed_checks: int = 0
    scorecard: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "violations": list(self.violations),
        }


def _reconstruct_args_from_sources(
    tool_name: str,
    primary_sources: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Best-effort reconstruction of tool args from primary source datasets for legacy records."""
    dataset: dict[str, Any] = {}
    for src in primary_sources:
        ds = json.loads(src.get("dataset_json") or "{}")
        if isinstance(ds, dict) and ds:
            dataset = ds
            break
    if not dataset:
        return None
    if tool_name in {"two_sample_ttest", "mann_whitney_u"}:
        if "treatment" in dataset and "control" in dataset:
            return {"treatment": dataset["treatment"], "control": dataset["control"]}
    elif tool_name in {"walk_forward_backtest", "rolling_sharpe_backtest"}:
        if "returns" in dataset:
            return {"returns": dataset["returns"]}
        if "treatment" in dataset and "control" in dataset:
            return {
                "returns": [
                    round(float(t) - float(c), 12)
                    for t, c in zip(dataset["treatment"], dataset["control"], strict=False)
                ]
            }
    elif tool_name == "bootstrap_ci":
        if "treatment" in dataset and "control" in dataset:
            return {"treatment": dataset["treatment"], "control": dataset["control"]}
        if "values" in dataset:
            return {"values": dataset["values"]}
    elif tool_name == "descriptive_stats" and "values" in dataset:
        return {"values": dataset["values"]}
    elif tool_name == "ols_regression" and "x" in dataset and "y" in dataset:
        return {"x": dataset["x"], "y": dataset["y"]}
    elif tool_name == "correlation_matrix" and "matrix" in dataset:
        return {"matrix": dataset["matrix"]}
    elif tool_name == "anova_oneway" and "groups" in dataset:
        return {"groups": dataset["groups"]}
    elif tool_name == "meta_analysis_pool" and "effects" in dataset and "std_errors" in dataset:
        return {"effects": dataset["effects"], "std_errors": dataset["std_errors"]}
    elif tool_name == "latency_percentile_eval":
        if "baseline_ms" in dataset and "candidate_ms" in dataset:
            return {"baseline_ms": dataset["baseline_ms"], "candidate_ms": dataset["candidate_ms"]}
        if "latencies_ms" in dataset:
            return {"latencies_ms": dataset["latencies_ms"]}
    elif tool_name == "anomaly_zscore_scan" and "observations" in dataset:
        return {"observations": dataset["observations"]}
    return None


def _match_hypothesis_tool_output(
    hyp_id: str,
    stored_hyp: dict[str, Any],
    plan_hyp_map: dict[str, dict[str, Any]],
    tool_rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match a hypothesis to its corresponding tool execution output."""
    if not tool_rows:
        return None
    target_tool = (plan_hyp_map.get(hyp_id) or {}).get("target_tool")
    if target_tool:
        for row in reversed(tool_rows):
            if row["tool_name"] == target_tool:
                return json.loads(row["output_json"])
    if stored_hyp.get("effect_size") is not None:
        eff = float(stored_hyp["effect_size"])
        for row in tool_rows:
            out = json.loads(row["output_json"])
            if out.get("effect_size") is not None and abs(float(out["effect_size"]) - eff) <= 1e-6:
                return out
    for row in reversed(tool_rows):
        if row["tool_name"] != "multiple_testing_correction":
            return json.loads(row["output_json"])
    return json.loads(tool_rows[-1]["output_json"])


def _same_metric(expected: Any, observed: Any, *, required: bool = False) -> bool:
    if expected is None or observed is None:
        return not required and expected is None and observed is None
    if isinstance(expected, bool) or isinstance(observed, bool):
        return False
    try:
        lhs, rhs = float(expected), float(observed)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(lhs) and math.isfinite(rhs) and abs(lhs - rhs) <= 1e-6


def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


class ResearchVerifier:
    """Independent verifier auditing citations, provenance graphs, tool math, and rigor."""

    def verify_report(
        self,
        db_store: ResearchDatabase,
        job_id: str,
        candidate_report: dict[str, Any],
    ) -> VerificationResult:
        with db_store.transaction() as db:
            job = db.execute("SELECT * FROM research_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not job:
                raise ResearchError(f"Unknown job_id for verification: {job_id}")
            job_dict = dict(job)
            sources = {
                row["source_id"]: dict(row)
                for row in db.execute(
                    "SELECT * FROM sources WHERE job_id = ?", (job_id,)
                ).fetchall()
            }
            tool_rows = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM tool_executions WHERE job_id = ? AND status = 'ok' "
                    "ORDER BY created_at ASC, rowid ASC",
                    (job_id,),
                ).fetchall()
            ]
            hyp_rows = {
                row["hypothesis_id"]: dict(row)
                for row in db.execute(
                    "SELECT * FROM hypotheses WHERE job_id = ?", (job_id,)
                ).fetchall()
            }
            edge_rows = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM citation_edges WHERE job_id = ?", (job_id,)
                ).fetchall()
            ]
            claim_rows = [
                dict(row)
                for row in db.execute("SELECT * FROM claims WHERE job_id = ?", (job_id,)).fetchall()
            ]

        plan_dict = json.loads(job_dict.get("plan_json") or "{}")
        plan_hyp_map = {
            str(h.get("hypothesis_id")): h
            for h in plan_dict.get("hypotheses", [])
            if isinstance(h, dict)
        }

        violations: list[str] = []
        citation_violations = 0
        repro_violations = 0
        stat_violations = 0
        transp_violations = 0

        # 1. Citation integrity
        citations = candidate_report.get("citations", [])
        citation_ok = True
        if not citations:
            citation_ok = False
            citation_violations += 1
            violations.append("missing_citations")

        for cite in citations:
            sid = cite.get("source_id")
            if not sid or sid not in sources:
                citation_ok = False
                citation_violations += 1
                violations.append(f"fabricated_citation:{sid}")
                continue
            src = sources[sid]
            if int(src["is_self_generated"]) == 1:
                citation_ok = False
                citation_violations += 1
                violations.append(f"circular_citation:{sid}")
            if cite.get("sha256") != src["sha256"]:
                citation_ok = False
                citation_violations += 1
                violations.append(f"provenance_mismatch:{sid}")

        # 2. Provenance graph cycle detection
        provenance_graph_ok = True
        edges = [(str(e["from_id"]), str(e["to_id"])) for e in edge_rows]
        if edges and detect_citation_cycles(edges):
            provenance_graph_ok = False
            violations.append("circular_citation_graph")

        # 3. Independent tool re-computation & statistical bounds audit
        reproducibility_ok = True
        statistical_rigor_ok = True
        recomputed_checks = 0
        primary_sources = [s for s in sources.values() if int(s["is_self_generated"]) == 0]
        source_by_id = {s["source_id"]: s for s in primary_sources}

        if not tool_rows:
            reproducibility_ok = False
            repro_violations += 1
            violations.append("no_tool_evidence")

        for row in tool_rows:
            recorded = json.loads(row["output_json"])
            args_data = json.loads(row.get("args_json") or "{}")

            # Statistical bounds audit on recorded tool output
            if recorded.get("p_value") is not None:
                p_val = float(recorded["p_value"])
                if not (0.0 <= p_val <= 1.0):
                    statistical_rigor_ok = False
                    stat_violations += 1
                    violations.append(f"invalid_p_value:{row['exec_id']}")

            if (
                recorded.get("ci_low") is not None
                and recorded.get("ci_high") is not None
                and recorded.get("effect_size") is not None
            ):
                ci_l = float(recorded["ci_low"])
                eff = float(recorded["effect_size"])
                ci_h = float(recorded["ci_high"])
                if not (ci_l - 1e-6 <= eff <= ci_h + 1e-6):
                    statistical_rigor_ok = False
                    stat_violations += 1
                    violations.append(f"invalid_confidence_interval:{row['exec_id']}")

            # Independent re-execution outside the executor
            recomp_args: dict[str, Any] | None = None
            if isinstance(args_data.get("adapted_args"), dict):
                recomp_args = args_data["adapted_args"]
            else:
                src_ids = args_data.get("payload_source_ids")
                candidate_srcs = (
                    [source_by_id[s_id] for s_id in src_ids if s_id in source_by_id]
                    if isinstance(src_ids, list) and src_ids
                    else primary_sources
                )
                recomp_args = _reconstruct_args_from_sources(row["tool_name"], candidate_srcs)

            if recomp_args is not None and row["tool_name"] in ALLOWED_TOOLS:
                try:
                    recomputed = run_sandboxed_tool(row["tool_name"], recomp_args)
                    recomputed_checks += 1
                    rec_eff = recorded.get("effect_size")
                    new_eff = recomputed.get("effect_size")
                    rec_p = recorded.get("p_value")
                    new_p = recomputed.get("p_value")
                    if not _same_metric(rec_eff, new_eff, required=True) or not _same_metric(
                        rec_p, new_p
                    ):
                        reproducibility_ok = False
                        repro_violations += 1
                        violations.append(f"recomputation_mismatch:{row['exec_id']}")
                except ResearchError:
                    reproducibility_ok = False
                    repro_violations += 1
                    violations.append(f"recomputation_mismatch:{row['exec_id']}")

        # 4. Hypothesis verification & sample-size rigor
        contradiction_scan = detect_contradictions(primary_sources, claim_rows)
        contradicting_sources = [s for s in primary_sources if s["stance"] == "contradicting"]

        reported_hyps = candidate_report.get("hypotheses", [])
        if not isinstance(reported_hyps, list) or not reported_hyps:
            reproducibility_ok = False
            repro_violations += 1
            violations.append("missing_hypotheses")
            reported_hyps = []

        has_negative_or_uncertain = (
            bool(contradicting_sources)
            or bool(contradiction_scan["has_contradiction"])
            or any(row["verdict"] in {"falsified", "inconclusive"} for row in hyp_rows.values())
        )
        seen_hyp_ids = set()
        for rep_h in reported_hyps:
            if not isinstance(rep_h, dict):
                reproducibility_ok = False
                repro_violations += 1
                violations.append("malformed_hypothesis")
                continue
            hid = str(rep_h.get("hypothesis_id") or "")
            if hid in seen_hyp_ids:
                reproducibility_ok = False
                repro_violations += 1
                violations.append(f"duplicate_hypothesis:{hid}")
                continue
            seen_hyp_ids.add(hid)
            stored = hyp_rows.get(hid)
            if not stored:
                reproducibility_ok = False
                repro_violations += 1
                violations.append(f"unknown_hypothesis:{hid}")
                continue
            if rep_h.get("verdict") != stored["verdict"]:
                reproducibility_ok = False
                repro_violations += 1
                violations.append(f"verdict_mismatch:{hid}")
            if not _same_metric(stored["effect_size"], rep_h.get("effect_size")):
                reproducibility_ok = False
                repro_violations += 1
                violations.append(f"metric_mismatch:{hid}")

            # Statistical rigor on hypothesis fields & sample floor
            if stored.get("p_value") is not None:
                hp = float(stored["p_value"])
                if not (0.0 <= hp <= 1.0):
                    statistical_rigor_ok = False
                    stat_violations += 1
                    violations.append(f"invalid_hypothesis_p_value:{hid}")
            if (
                stored.get("ci_low") is not None
                and stored.get("ci_high") is not None
                and stored.get("effect_size") is not None
            ):
                if not (
                    float(stored["ci_low"]) - 1e-6
                    <= float(stored["effect_size"])
                    <= float(stored["ci_high"]) + 1e-6
                ):
                    statistical_rigor_ok = False
                    stat_violations += 1
                    violations.append(f"invalid_hypothesis_ci:{hid}")

            matched_out = _match_hypothesis_tool_output(hid, stored, plan_hyp_map, tool_rows)
            if matched_out is not None and matched_out.get("n_samples") is not None:
                n_samples = int(matched_out["n_samples"])
                min_samples = int(stored["min_samples"])
                if stored["verdict"] == "supported" and n_samples < min_samples:
                    statistical_rigor_ok = False
                    stat_violations += 1
                    violations.append(f"insufficient_sample_verdict:{hid}")

        for hid in sorted(hyp_rows.keys() - seen_hyp_ids):
            reproducibility_ok = False
            repro_violations += 1
            violations.append(f"omitted_hypothesis:{hid}")

        # 5. Transparency checks
        transparency_ok = True
        if not _has_text(candidate_report.get("uncertainty_summary")):
            transparency_ok = False
            transp_violations += 1
            violations.append("missing_uncertainty_summary")
        if has_negative_or_uncertain and not _has_text(
            candidate_report.get("negative_results_summary")
        ):
            transparency_ok = False
            transp_violations += 1
            violations.append("missing_negative_results_disclosure")

        def _dim_score(ok: bool, n_viol: int) -> float:
            return 1.0 if ok else round(max(0.0, 1.0 - 0.5 * max(1, n_viol)), 4)

        scorecard = {
            "citation": _dim_score(citation_ok, citation_violations),
            "reproducibility": _dim_score(reproducibility_ok, repro_violations),
            "statistical_rigor": _dim_score(statistical_rigor_ok, stat_violations),
            "transparency": _dim_score(transparency_ok, transp_violations),
            "provenance_graph": 1.0 if provenance_graph_ok else 0.0,
        }
        rubric_score = round(sum(scorecard.values()) / len(scorecard), 4)
        passed = (
            citation_ok
            and reproducibility_ok
            and statistical_rigor_ok
            and transparency_ok
            and provenance_graph_ok
            and len(violations) == 0
        )
        return VerificationResult(
            passed=passed,
            rubric_score=rubric_score,
            citation_integrity=citation_ok,
            reproducibility_ok=reproducibility_ok,
            transparency_ok=transparency_ok,
            violations=tuple(violations),
            checked_citations=len(citations),
            statistical_rigor_ok=statistical_rigor_ok,
            provenance_graph_ok=provenance_graph_ok,
            recomputed_checks=recomputed_checks,
            scorecard=scorecard,
        )


class HTTPProvenanceSourceAdapter:
    """Optional Project 82 adapter enforcing SSRF controls and SHA-256 verification."""

    def __init__(
        self,
        endpoint_url: str,
        bearer_token: str,
        allowed_hosts: set[str] | None = None,
        transport: httpx.BaseTransport | None = None,
        resolve_dns: bool = False,
    ) -> None:
        self.endpoint_url = validate_remote_url(
            endpoint_url, allowed_hosts=allowed_hosts, resolve_dns=resolve_dns
        )
        self.bearer_token = bearer_token
        self.transport = transport

    def fetch_sources(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        with httpx.Client(timeout=10.0, transport=self.transport) as client:
            resp = client.post(
                self.endpoint_url,
                headers={"Authorization": f"Bearer {self.bearer_token}"},
                json={"question": query, "top_k": top_k},
            )
            resp.raise_for_status()
            data = resp.json()
        results: list[dict[str, Any]] = []
        for idx, cite in enumerate(data.get("citations", []), start=1):
            raw_text = str(cite.get("quote") or cite.get("text") or "")
            clean_text, flags = sanitize_source_text(raw_text)
            digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            results.append(
                {
                    "title": str(cite.get("title") or f"remote_citation_{idx}"),
                    "origin": self.endpoint_url,
                    "content": clean_text,
                    "sha256": digest,
                    "stance": str(cite.get("stance") or "neutral"),
                    "injection_flags": flags,
                    "metadata": {"adapter": "project82_http", "doc_id": cite.get("doc_id")},
                }
            )
        return results


def export_hypotheses_for_trading_agent(
    db_store: ResearchDatabase, job_id: str
) -> list[dict[str, Any]]:
    """Export verified hypotheses cleanly for Project 81 without sharing storage."""
    with db_store.transaction() as db:
        report_row = db.execute(
            "SELECT verification_json FROM reports WHERE job_id = ?", (job_id,)
        ).fetchone()
        if not report_row:
            raise ResearchError(f"No verified report found for job {job_id}")
        verification = json.loads(report_row["verification_json"])
        if not verification.get("passed"):
            raise ResearchError(f"Cannot export unverified research report for job {job_id}")
        hyp_rows = db.execute("SELECT * FROM hypotheses WHERE job_id = ?", (job_id,)).fetchall()
        sources = {
            r["source_id"]: r["sha256"]
            for r in db.execute(
                "SELECT source_id, sha256 FROM sources WHERE job_id = ?", (job_id,)
            ).fetchall()
        }

    exports: list[dict[str, Any]] = []
    for row in hyp_rows:
        source_ids = json.loads(row["evidence_source_ids"])
        exports.append(
            {
                "source_project": "autonomous-research-ai-system",
                "job_id": job_id,
                "hypothesis_id": row["hypothesis_id"],
                "statement": row["statement"],
                "metric": row["metric"],
                "verdict": row["verdict"],
                "effect_size": row["effect_size"],
                "p_value": row["p_value"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "uncertainty_note": row["uncertainty_note"],
                "verified_by_audit": True,
                "provenance_hashes": {sid: sources[sid] for sid in source_ids if sid in sources},
            }
        )
    return exports


def _format_markdown_report(bundle: dict[str, Any]) -> str:
    """Render a deterministic, human-readable Markdown summary for an exported research bundle."""
    lines: list[str] = [
        f"# Research Report: {bundle['job_id']}",
        "",
        f"- **Question:** {bundle['question']}",
        f"- **Domain:** `{bundle['domain']}` | "
        f"**Workflow Profile:** `{bundle['workflow_profile']}`",
        f"- **Status:** `{bundle['status']}`",
        "",
        "## Hypotheses & Verdicts",
        "",
        "| ID | Verdict | Effect Size | 95% CI | p-value | Statement |",
        "| --- | --- | ---: | --- | ---: | --- |",
    ]
    for h in bundle.get("hypotheses", []):
        eff = f"{h['effect_size']:.6f}" if h.get("effect_size") is not None else "n/a"
        pv = f"{h['p_value']:.6f}" if h.get("p_value") is not None else "n/a"
        ci = (
            f"[{h['ci_low']:.4f}, {h['ci_high']:.4f}]"
            if h.get("ci_low") is not None and h.get("ci_high") is not None
            else "n/a"
        )
        stmt = str(h.get("statement", "")).replace("|", "\\|")
        lines.append(
            f"| {h.get('hypothesis_id', '?')} | {h.get('verdict', '?')} | "
            f"{eff} | {ci} | {pv} | {stmt} |"
        )

    report = bundle.get("report") or {}
    verification = bundle.get("verification") or {}
    lines.extend(
        [
            "",
            "## Uncertainty & Negative Results",
            "",
            f"- **Uncertainty Summary:** {report.get('uncertainty_summary') or 'None reported.'}",
            f"- **Negative Results Disclosure:** "
            f"{report.get('negative_results_summary') or 'None reported.'}",
            "",
            "## Citations & Provenance",
            "",
        ]
    )
    for src in bundle.get("sources", []):
        lines.append(
            f"- `{src['source_id']}` ({src['title']}, stance=`{src['stance']}`, "
            f"sha256=`{src['sha256']}`)"
        )

    lines.extend(
        [
            "",
            "## Verification Gate",
            "",
            f"- **Passed:** `{verification.get('passed')}` | "
            f"**Rubric Score:** `{verification.get('rubric_score')}`",
            f"- **Recomputed Checks:** `{verification.get('recomputed_checks', 0)}`",
            f"- **Scorecard:** `{json.dumps(verification.get('scorecard', {}), sort_keys=True)}`",
        ]
    )
    if verification.get("violations"):
        lines.append(f"- **Violations:** {', '.join(verification['violations'])}")
    return "\n".join(lines) + "\n"


def export_research_bundle(db_store: ResearchDatabase, job_id: str) -> dict[str, Any]:
    """Export a complete, reproducible JSON + Markdown research bundle for a job."""
    with db_store.transaction() as db:
        job_row = db.execute("SELECT * FROM research_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not job_row:
            raise ResearchError(f"Unknown job_id: {job_id}")
        job = dict(job_row)
        sources = [
            {
                "source_id": r["source_id"],
                "title": r["title"],
                "origin": r["origin"],
                "sha256": r["sha256"],
                "stance": r["stance"],
                "is_self_generated": bool(r["is_self_generated"]),
                "injection_blocked": bool(r["injection_blocked"]),
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "acquired_at": r["acquired_at"],
            }
            for r in db.execute(
                "SELECT * FROM sources WHERE job_id = ? ORDER BY acquired_at ASC, source_id ASC",
                (job_id,),
            ).fetchall()
        ]
        claims = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM claims WHERE job_id = ? ORDER BY claim_id ASC", (job_id,)
            ).fetchall()
        ]
        citation_edges = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM citation_edges WHERE job_id = ? ORDER BY edge_id ASC", (job_id,)
            ).fetchall()
        ]
        hypotheses = [
            {
                **dict(r),
                "evidence_source_ids": json.loads(r["evidence_source_ids"] or "[]"),
            }
            for r in db.execute(
                "SELECT * FROM hypotheses WHERE job_id = ? ORDER BY hypothesis_id ASC", (job_id,)
            ).fetchall()
        ]
        tool_executions = [
            {
                "exec_id": r["exec_id"],
                "step_id": r["step_id"],
                "tool_name": r["tool_name"],
                "args": json.loads(r["args_json"] or "{}"),
                "output": json.loads(r["output_json"] or "{}"),
                "duration_ms": r["duration_ms"],
                "status": r["status"],
                "created_at": r["created_at"],
            }
            for r in db.execute(
                "SELECT * FROM tool_executions WHERE job_id = ? ORDER BY created_at ASC, rowid ASC",
                (job_id,),
            ).fetchall()
        ]
        telemetry = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM step_telemetry WHERE job_id = ? ORDER BY telemetry_id ASC",
                (job_id,),
            ).fetchall()
        ]
        report_row = db.execute(
            "SELECT report_json, verification_json, created_at FROM reports WHERE job_id = ?",
            (job_id,),
        ).fetchone()

    audit_ok, audit_count = db_store.verify_audit_chain()
    report_obj = json.loads(report_row["report_json"]) if report_row else None
    verification_obj = json.loads(report_row["verification_json"]) if report_row else None

    core_bundle: dict[str, Any] = {
        "bundle_version": "1.0.0",
        "job_id": job_id,
        "question": job["question"],
        "domain": job["domain"],
        "status": job["status"],
        "workflow_profile": job.get("workflow_profile", "standard"),
        "budget": json.loads(job["budget_json"]),
        "budget_usage": json.loads(job.get("budget_usage_json") or "{}"),
        "plan": json.loads(job["plan_json"]),
        "sources": sources,
        "claims": claims,
        "citation_edges": citation_edges,
        "hypotheses": hypotheses,
        "tool_executions": tool_executions,
        "telemetry": telemetry,
        "report": report_obj,
        "verification": verification_obj,
        "audit_chain": {"verified": audit_ok, "entries": audit_count},
    }
    bundle_sha256 = hashlib.sha256(_canonical_json(core_bundle).encode("utf-8")).hexdigest()
    bundle = {
        **core_bundle,
        "bundle_sha256": bundle_sha256,
        "exported_at": utc_now_iso(),
    }
    bundle["markdown_report"] = _format_markdown_report(bundle)
    return bundle
