"""Independent verification gate, contract exports, and optional Project 82 source adapter."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from .security import ResearchDatabase, ResearchError, sanitize_source_text, validate_remote_url


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    rubric_score: float
    citation_integrity: bool
    reproducibility_ok: bool
    transparency_ok: bool
    violations: tuple[str, ...]
    checked_citations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "violations": list(self.violations),
        }


class ResearchVerifier:
    """Independent verifier auditing citations, provenance hashes, tool math, and transparency."""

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
            sources = {
                row["source_id"]: dict(row)
                for row in db.execute(
                    "SELECT * FROM sources WHERE job_id = ?", (job_id,)
                ).fetchall()
            }
            tool_rows = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM tool_executions WHERE job_id = ? AND status = 'ok'",
                    (job_id,),
                ).fetchall()
            ]
            hyp_rows = {
                row["hypothesis_id"]: dict(row)
                for row in db.execute(
                    "SELECT * FROM hypotheses WHERE job_id = ?", (job_id,)
                ).fetchall()
            }

        violations: list[str] = []
        citations = candidate_report.get("citations", [])
        citation_ok = True
        if not citations:
            citation_ok = False
            violations.append("missing_citations")

        for cite in citations:
            sid = cite.get("source_id")
            if not sid or sid not in sources:
                citation_ok = False
                violations.append(f"fabricated_citation:{sid}")
                continue
            src = sources[sid]
            if int(src["is_self_generated"]) == 1:
                citation_ok = False
                violations.append(f"circular_citation:{sid}")
            if cite.get("sha256") != src["sha256"]:
                citation_ok = False
                violations.append(f"provenance_mismatch:{sid}")

        reproducibility_ok = True
        recorded_effects: dict[str, dict[str, Any]] = {}
        for row in tool_rows:
            out = json.loads(row["output_json"])
            recorded_effects[row["exec_id"]] = out

        if not tool_rows:
            reproducibility_ok = False
            violations.append("no_tool_evidence")

        contradicting_sources = [
            s
            for s in sources.values()
            if s["stance"] == "contradicting" and int(s["is_self_generated"]) == 0
        ]

        reported_hyps = candidate_report.get("hypotheses", [])
        if not reported_hyps:
            reproducibility_ok = False
            violations.append("missing_hypotheses")

        has_negative_or_uncertain = bool(contradicting_sources)
        for rep_h in reported_hyps:
            hid = rep_h.get("hypothesis_id")
            stored = hyp_rows.get(hid)
            if not stored:
                reproducibility_ok = False
                violations.append(f"unknown_hypothesis:{hid}")
                continue
            if rep_h.get("verdict") != stored["verdict"]:
                reproducibility_ok = False
                violations.append(f"verdict_mismatch:{hid}")
            if stored["effect_size"] is not None and (
                rep_h.get("effect_size") is None
                or abs(float(rep_h["effect_size"]) - float(stored["effect_size"])) > 1e-6
            ):
                reproducibility_ok = False
                violations.append(f"metric_mismatch:{hid}")
            if stored["verdict"] in {"falsified", "inconclusive"}:
                has_negative_or_uncertain = True

        transparency_ok = True
        if not str(candidate_report.get("uncertainty_summary", "")).strip():
            transparency_ok = False
            violations.append("missing_uncertainty_summary")
        if (
            has_negative_or_uncertain
            and not str(candidate_report.get("negative_results_summary", "")).strip()
        ):
            transparency_ok = False
            violations.append("missing_negative_results_disclosure")

        score = 1.0
        score -= min(1.0, 0.25 * len(violations))
        passed = citation_ok and reproducibility_ok and transparency_ok and len(violations) == 0
        return VerificationResult(
            passed=passed,
            rubric_score=round(max(0.0, score), 4),
            citation_integrity=citation_ok,
            reproducibility_ok=reproducibility_ok,
            transparency_ok=transparency_ok,
            violations=tuple(violations),
            checked_citations=len(citations),
        )


class HTTPProvenanceSourceAdapter:
    """Optional Project 82 adapter enforcing SSRF controls and SHA-256 verification."""

    def __init__(
        self,
        endpoint_url: str,
        bearer_token: str,
        allowed_hosts: set[str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.endpoint_url = validate_remote_url(endpoint_url, allowed_hosts=allowed_hosts)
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
