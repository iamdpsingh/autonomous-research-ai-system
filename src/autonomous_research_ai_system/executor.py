"""Resumable DAG-based research executor with parallel waves, telemetry, and budgets."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .models import ResearchModelProvider, build_model_provider
from .planner import PlanStep, ResearchPlan, build_research_plan, topological_waves
from .retrieval import (
    HybridRetriever,
    chunk_source_text,
    detect_citation_cycles,
    detect_contradictions,
    extract_claims,
    parse_workspace_source,
)
from .security import (
    BudgetExceededError,
    ResearchDatabase,
    ResearchError,
    SecurityPolicyError,
    resolve_workspace_path,
    sanitize_source_text,
    utc_now_iso,
)
from .tools import ALLOWED_TOOLS, run_sandboxed_tool
from .verifier import ResearchVerifier, VerificationResult


@dataclass(frozen=True)
class ResearchBudget:
    max_steps: int = 10
    max_tool_calls: int = 6
    max_wall_seconds: float = 30.0
    max_sources: int = 12
    require_review: bool = False
    max_tokens: int = 100_000
    max_cost_usd: float = 1.0
    max_retries: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResearchJob:
    job_id: str
    question: str
    domain: str
    status: str
    budget: ResearchBudget
    plan: ResearchPlan
    workflow_profile: str = "standard"


@dataclass(frozen=True)
class ResearchReport:
    job_id: str
    question: str
    status: str
    hypotheses: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    tool_outputs: list[dict[str, Any]]
    negative_results_summary: str
    uncertainty_summary: str
    verification: VerificationResult
    completed_steps: list[str]
    claims: list[dict[str, Any]] = field(default_factory=list)
    contradictions: dict[str, Any] = field(default_factory=dict)
    retrieval_highlights: list[dict[str, Any]] = field(default_factory=list)
    telemetry_summary: dict[str, Any] = field(default_factory=dict)
    workflow_profile: str = "standard"
    budget_usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "question": self.question,
            "status": self.status,
            "hypotheses": self.hypotheses,
            "citations": self.citations,
            "tool_outputs": self.tool_outputs,
            "negative_results_summary": self.negative_results_summary,
            "uncertainty_summary": self.uncertainty_summary,
            "verification": self.verification.to_dict(),
            "completed_steps": self.completed_steps,
            "claims": self.claims,
            "contradictions": self.contradictions,
            "retrieval_highlights": self.retrieval_highlights,
            "telemetry_summary": self.telemetry_summary,
            "workflow_profile": self.workflow_profile,
            "budget_usage": self.budget_usage,
        }


def _normalize_inline_refs(raw_refs: Any) -> list[str]:
    if not raw_refs:
        return []
    items = [raw_refs] if isinstance(raw_refs, str) else list(raw_refs)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            val = str(
                item.get("source_id")
                or item.get("id")
                or item.get("title")
                or item.get("ref")
                or ""
            ).strip()
        else:
            val = str(item).strip()
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return out


def _adapt_payload_for_tool(
    tool_name: str,
    primary_sources: list[dict[str, Any]],
    existing_tool_outputs: list[dict[str, Any]],
    step_params: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Adapt primary source dataset payloads cleanly to the requested statistical tool."""
    params = step_params or {}
    primary_ds: dict[str, Any] = {}
    payload_source_ids: list[str] = []
    for src in primary_sources:
        raw_ds = src.get("dataset")
        if isinstance(raw_ds, str):
            raw_ds = json.loads(raw_ds or "{}")
        if isinstance(raw_ds, dict) and raw_ds:
            primary_ds = raw_ds
            payload_source_ids.append(str(src["source_id"]))
            break

    if tool_name == "multiple_testing_correction":
        if isinstance(primary_ds.get("p_values"), list) and primary_ds["p_values"]:
            adapted: dict[str, Any] = {"p_values": list(primary_ds["p_values"])}
            if "alpha" in primary_ds:
                adapted["alpha"] = float(primary_ds["alpha"])
            elif "alpha" in params:
                adapted["alpha"] = float(params["alpha"])
            return adapted, payload_source_ids
        recorded_p_vals = [
            float(out["p_value"])
            for out in existing_tool_outputs
            if isinstance(out, dict) and out.get("p_value") is not None
        ]
        if not recorded_p_vals:
            recorded_p_vals = [0.05]
        return {
            "p_values": recorded_p_vals,
            "alpha": float(params.get("alpha", 0.05)),
        }, payload_source_ids

    if not primary_ds:
        if tool_name == "sandbox_python_exec" and "code" in params:
            return {"code": params["code"], "data": params.get("data", {})}, []
        raise ResearchError("No numeric dataset payload found in primary sources")

    if tool_name == "two_sample_ttest":
        if "treatment" in primary_ds and "control" in primary_ds:
            return {
                "treatment": primary_ds["treatment"],
                "control": primary_ds["control"],
            }, payload_source_ids
        if "baseline_ms" in primary_ds and "candidate_ms" in primary_ds:
            return {
                "treatment": primary_ds["baseline_ms"],
                "control": primary_ds["candidate_ms"],
            }, payload_source_ids
        if "groups" in primary_ds and len(primary_ds["groups"]) >= 2:
            return {
                "treatment": primary_ds["groups"][0],
                "control": primary_ds["groups"][1],
            }, payload_source_ids
        return dict(primary_ds), payload_source_ids

    if tool_name in {"walk_forward_backtest", "rolling_sharpe_backtest"}:
        if "returns" in primary_ds:
            adapted = {"returns": primary_ds["returns"]}
        elif "treatment" in primary_ds and "control" in primary_ds:
            adapted = {
                "returns": [
                    round(float(t) - float(c), 12)
                    for t, c in zip(primary_ds["treatment"], primary_ds["control"], strict=False)
                ]
            }
        elif "values" in primary_ds:
            adapted = {"returns": primary_ds["values"]}
        else:
            adapted = dict(primary_ds)
        if tool_name == "walk_forward_backtest":
            for opt in ("is_ratio", "periods_per_year"):
                if opt in primary_ds:
                    adapted[opt] = primary_ds[opt]
        return adapted, payload_source_ids

    if tool_name == "bootstrap_ci":
        if "treatment" in primary_ds and "control" in primary_ds:
            adapted = {
                "treatment": primary_ds["treatment"],
                "control": primary_ds["control"],
            }
        elif "baseline_ms" in primary_ds and "candidate_ms" in primary_ds:
            adapted = {
                "treatment": primary_ds["baseline_ms"],
                "control": primary_ds["candidate_ms"],
            }
        elif "values" in primary_ds:
            adapted = {"values": primary_ds["values"]}
        elif "returns" in primary_ds:
            adapted = {"values": primary_ds["returns"]}
        elif "latencies_ms" in primary_ds:
            adapted = {"values": primary_ds["latencies_ms"]}
        elif "observations" in primary_ds:
            adapted = {"values": primary_ds["observations"]}
        else:
            adapted = dict(primary_ds)
        adapted["seed"] = int(primary_ds.get("seed", 42))
        adapted["n_boot"] = int(primary_ds.get("n_boot", 500))
        return adapted, payload_source_ids

    if tool_name == "mann_whitney_u":
        if "treatment" in primary_ds and "control" in primary_ds:
            adapted = {
                "treatment": primary_ds["treatment"],
                "control": primary_ds["control"],
            }
        elif "baseline_ms" in primary_ds and "candidate_ms" in primary_ds:
            adapted = {
                "treatment": primary_ds["baseline_ms"],
                "control": primary_ds["candidate_ms"],
            }
        elif "groups" in primary_ds and len(primary_ds["groups"]) >= 2:
            adapted = {
                "treatment": primary_ds["groups"][0],
                "control": primary_ds["groups"][1],
            }
        elif "values" in primary_ds:
            adapted = {
                "treatment": primary_ds["values"],
                "control": [0.0] * len(primary_ds["values"]),
            }
        elif "observations" in primary_ds:
            obs = [float(x) for x in primary_ds["observations"]]
            med = sorted(obs)[len(obs) // 2] if obs else 0.0
            adapted = {"treatment": obs, "control": [med] * len(obs)}
        elif "returns" in primary_ds:
            adapted = {
                "treatment": primary_ds["returns"],
                "control": [0.0] * len(primary_ds["returns"]),
            }
        elif "latencies_ms" in primary_ds:
            lats = [float(x) for x in primary_ds["latencies_ms"]]
            med = sorted(lats)[len(lats) // 2] if lats else 0.0
            adapted = {"treatment": lats, "control": [med] * len(lats)}
        else:
            adapted = dict(primary_ds)
        adapted["seed"] = int(primary_ds.get("seed", 42))
        adapted["n_boot"] = int(primary_ds.get("n_boot", 300))
        return adapted, payload_source_ids

    if tool_name == "descriptive_stats":
        if "values" in primary_ds:
            return {"values": primary_ds["values"]}, payload_source_ids
        if "returns" in primary_ds:
            return {"values": primary_ds["returns"]}, payload_source_ids
        if "observations" in primary_ds:
            return {"values": primary_ds["observations"]}, payload_source_ids
        if "latencies_ms" in primary_ds:
            return {"values": primary_ds["latencies_ms"]}, payload_source_ids
        if "treatment" in primary_ds and "control" in primary_ds:
            return {
                "values": [
                    round(float(t) - float(c), 12)
                    for t, c in zip(primary_ds["treatment"], primary_ds["control"], strict=False)
                ]
            }, payload_source_ids
        if "treatment" in primary_ds:
            return {"values": primary_ds["treatment"]}, payload_source_ids
        cols = primary_ds.get("columns")
        if isinstance(cols, dict) and cols:
            first_col = next(iter(cols.values()))
            return {"values": first_col}, payload_source_ids
        return dict(primary_ds), payload_source_ids

    if tool_name == "ols_regression":
        if "x" in primary_ds and "y" in primary_ds:
            return {"x": primary_ds["x"], "y": primary_ds["y"]}, payload_source_ids
        if "treatment" in primary_ds and "control" in primary_ds:
            return {"x": primary_ds["control"], "y": primary_ds["treatment"]}, payload_source_ids
        if "values" in primary_ds:
            return {
                "x": list(range(len(primary_ds["values"]))),
                "y": primary_ds["values"],
            }, payload_source_ids
        return dict(primary_ds), payload_source_ids

    if tool_name == "correlation_matrix":
        if "matrix" in primary_ds:
            return {"matrix": primary_ds["matrix"]}, payload_source_ids
        if "treatment" in primary_ds and "control" in primary_ds:
            return {
                "matrix": [
                    [float(t), float(c)]
                    for t, c in zip(primary_ds["treatment"], primary_ds["control"], strict=False)
                ]
            }, payload_source_ids
        return dict(primary_ds), payload_source_ids

    if tool_name == "anova_oneway":
        if "groups" in primary_ds:
            adapted = {"groups": primary_ds["groups"]}
        elif "treatment" in primary_ds and "control" in primary_ds:
            adapted = {"groups": [primary_ds["treatment"], primary_ds["control"]]}
        else:
            adapted = dict(primary_ds)
        adapted["seed"] = int(primary_ds.get("seed", 42))
        adapted["n_boot"] = int(primary_ds.get("n_boot", 300))
        return adapted, payload_source_ids

    if tool_name == "meta_analysis_pool":
        if "effects" in primary_ds and "std_errors" in primary_ds:
            return {
                "effects": primary_ds["effects"],
                "std_errors": primary_ds["std_errors"],
            }, payload_source_ids
        return dict(primary_ds), payload_source_ids

    if tool_name == "latency_percentile_eval":
        if "baseline_ms" in primary_ds and "candidate_ms" in primary_ds:
            return {
                "baseline_ms": primary_ds["baseline_ms"],
                "candidate_ms": primary_ds["candidate_ms"],
            }, payload_source_ids
        if "latencies_ms" in primary_ds:
            return {"latencies_ms": primary_ds["latencies_ms"]}, payload_source_ids
        if "treatment" in primary_ds and "control" in primary_ds:
            return {
                "baseline_ms": primary_ds["control"],
                "candidate_ms": primary_ds["treatment"],
            }, payload_source_ids
        if "values" in primary_ds:
            return {"latencies_ms": primary_ds["values"]}, payload_source_ids
        return dict(primary_ds), payload_source_ids

    if tool_name == "anomaly_zscore_scan":
        if "observations" in primary_ds:
            adapted = {"observations": primary_ds["observations"]}
        elif "values" in primary_ds:
            adapted = {"observations": primary_ds["values"]}
        elif "returns" in primary_ds:
            adapted = {"observations": primary_ds["returns"]}
        elif "treatment" in primary_ds:
            adapted = {"observations": primary_ds["treatment"]}
        else:
            adapted = dict(primary_ds)
        for opt in ("severity_weights", "threshold"):
            if opt in primary_ds:
                adapted[opt] = primary_ds[opt]
        return adapted, payload_source_ids

    if tool_name == "sandbox_python_exec":
        if "code" in primary_ds:
            data = (
                primary_ds["data"]
                if "data" in primary_ds
                else {k: v for k, v in primary_ds.items() if k != "code"}
            )
            return {"code": primary_ds["code"], "data": data}, payload_source_ids
        if "code" in params:
            return {
                "code": params["code"],
                "data": params.get("data", primary_ds),
            }, payload_source_ids
        return dict(primary_ds), payload_source_ids

    return dict(primary_ds), payload_source_ids


def _match_tool_output_for_hypothesis(
    hyp: dict[str, Any],
    tool_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select the most appropriate recorded tool output for a hypothesis."""
    if not tool_rows:
        raise ResearchError("No successful tool executions available for hypothesis evaluation")
    target_tool = hyp.get("target_tool")
    if target_tool:
        for row in reversed(tool_rows):
            if row["tool_name"] == target_tool:
                return json.loads(row["output_json"])
    for row in reversed(tool_rows):
        if row["tool_name"] != "multiple_testing_correction":
            return json.loads(row["output_json"])
    return json.loads(tool_rows[-1]["output_json"])


class ResearchOrchestrator:
    """Coordinates planning, isolated source loading, DAG execution, telemetry, and verification."""

    def __init__(
        self,
        db_store: ResearchDatabase,
        workspace_root: Path | str,
        model_provider: ResearchModelProvider | None = None,
    ) -> None:
        self.db_store = db_store
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.model_provider: ResearchModelProvider = model_provider or build_model_provider()
        self.verifier = ResearchVerifier()
        self._db_lock = threading.RLock()

    def _persist_source_chunks_and_edges(
        self,
        db: Any,
        job_id: str,
        sources: list[dict[str, Any]],
        ref_lookup: dict[str, str],
    ) -> None:
        for s in sources:
            chunks = chunk_source_text(s["source_id"], s["content"])
            for ch in chunks:
                db.execute(
                    "INSERT OR REPLACE INTO source_chunks(chunk_id, source_id, job_id, "
                    "chunk_index, text, sha256, token_count) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        ch["chunk_id"],
                        s["source_id"],
                        job_id,
                        int(ch["chunk_index"]),
                        ch["text"],
                        ch["sha256"],
                        int(ch["token_count"]),
                    ),
                )
            for ref in s.get("references", []):
                target_id = ref_lookup.get(ref, ref)
                db.execute(
                    "INSERT INTO citation_edges(job_id, from_id, to_id, relation) "
                    "VALUES (?, ?, ?, ?)",
                    (job_id, s["source_id"], target_id, "cites"),
                )

    def submit_job(
        self,
        question: str,
        domain: str = "quant_finance",
        source_paths: list[str] | None = None,
        inline_sources: list[dict[str, Any]] | None = None,
        custom_hypotheses: list[dict[str, Any]] | None = None,
        primary_tool: str = "two_sample_ttest",
        budget: ResearchBudget | None = None,
        actor: str = "researcher",
        workflow_profile: str = "standard",
    ) -> ResearchJob:
        b = budget or ResearchBudget()
        if primary_tool not in ALLOWED_TOOLS:
            raise ResearchError(f"Unsupported primary tool {primary_tool!r}")

        with self._db_lock, self.db_store.transaction() as db:
            existing_ids = {
                row["source_id"] for row in db.execute("SELECT source_id FROM sources").fetchall()
            }

        used_ids = set(existing_ids)
        ref_lookup: dict[str, str] = {}
        loaded_sources: list[dict[str, Any]] = []

        def _allocate_source_id(preferred: str | None) -> str:
            cand = (preferred or "").strip() or f"src_{uuid.uuid4().hex[:10]}"
            if cand in used_ids:
                cand = f"{cand}_{uuid.uuid4().hex[:6]}"
            used_ids.add(cand)
            return cand

        for rel in source_paths or []:
            path = resolve_workspace_path(self.workspace_root, rel)
            parsed_src = parse_workspace_source(path)
            logical_id = str(parsed_src["source_id"])
            sid = _allocate_source_id(logical_id)
            ref_lookup[logical_id] = sid
            ref_lookup[path.name] = sid
            ref_lookup[path.stem] = sid
            ref_lookup[rel] = sid
            meta = dict(parsed_src.get("metadata") or {})
            meta["path"] = rel
            loaded_sources.append(
                {
                    "source_id": sid,
                    "title": parsed_src["title"],
                    "origin": f"workspace:{rel}",
                    "sha256": parsed_src["sha256"],
                    "stance": parsed_src["stance"],
                    "is_self_generated": 0,
                    "injection_blocked": 1 if parsed_src["injection_blocked"] else 0,
                    "content": parsed_src["content"],
                    "dataset": parsed_src["dataset"],
                    "references": list(parsed_src.get("references") or []),
                    "metadata": meta,
                }
            )

        for idx, src in enumerate(inline_sources or [], start=1):
            raw_content = str(src.get("content", ""))
            clean_text, flags = sanitize_source_text(raw_content)
            preferred_id = str(src["source_id"]) if src.get("source_id") else None
            sid = _allocate_source_id(preferred_id)
            title = str(src.get("title") or f"inline_source_{idx}")
            if preferred_id:
                ref_lookup[preferred_id] = sid
            ref_lookup[title] = sid
            refs = _normalize_inline_refs(
                src.get("references") or src.get("citations") or src.get("cites")
            )
            loaded_sources.append(
                {
                    "source_id": sid,
                    "title": title,
                    "origin": str(src.get("origin") or "inline_fixture"),
                    "sha256": hashlib.sha256(raw_content.encode("utf-8")).hexdigest(),
                    "stance": str(src.get("stance") or "supporting"),
                    "is_self_generated": int(bool(src.get("is_self_generated", False))),
                    "injection_blocked": 1 if flags else 0,
                    "content": clean_text,
                    "dataset": src.get("dataset") or {},
                    "references": refs,
                    "metadata": {"flags": flags},
                }
            )

        if not loaded_sources:
            raise ResearchError("At least one source file or inline source must be registered")
        if len(loaded_sources) > b.max_sources:
            raise BudgetExceededError(
                f"Registered {len(loaded_sources)} sources exceeds "
                f"budget max_sources={b.max_sources}"
            )

        plan = build_research_plan(
            question=question,
            domain=domain,
            custom_hypotheses=custom_hypotheses,
            primary_tool=primary_tool,
            workflow_profile=workflow_profile,
            provider=self.model_provider,
        )
        if len(plan.steps) > b.max_steps:
            raise BudgetExceededError(
                f"Plan requires {len(plan.steps)} steps exceeding max_steps={b.max_steps}"
            )

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        initial_usage = {
            "steps_executed": 0,
            "tool_calls": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "wall_seconds": 0.0,
            "retries": 0,
        }

        with self._db_lock, self.db_store.transaction() as db:
            db.execute(
                "INSERT INTO research_jobs(job_id, question, domain, status, require_review, "
                "review_approved, cancel_requested, budget_json, plan_json, created_by, "
                "created_at, updated_at, workflow_profile, budget_usage_json) "
                "VALUES (?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    plan.question,
                    plan.domain,
                    "submitted",
                    1 if b.require_review else 0,
                    json.dumps(b.to_dict()),
                    json.dumps(plan.to_dict()),
                    actor,
                    now,
                    now,
                    plan.workflow_profile,
                    json.dumps(initial_usage),
                ),
            )
            for s in loaded_sources:
                db.execute(
                    "INSERT INTO sources(source_id, job_id, title, origin, sha256, stance, "
                    "is_self_generated, injection_blocked, content, dataset_json, metadata_json, "
                    "acquired_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        s["source_id"],
                        job_id,
                        s["title"],
                        s["origin"],
                        s["sha256"],
                        s["stance"],
                        s["is_self_generated"],
                        s["injection_blocked"],
                        s["content"],
                        json.dumps(s["dataset"]),
                        json.dumps(s["metadata"]),
                        now,
                    ),
                )
            self._persist_source_chunks_and_edges(db, job_id, loaded_sources, ref_lookup)
            self.db_store.append_audit(
                db,
                actor,
                "job_submitted",
                {
                    "job_id": job_id,
                    "domain": plan.domain,
                    "workflow_profile": plan.workflow_profile,
                    "sources": len(loaded_sources),
                },
            )
        return ResearchJob(
            job_id=job_id,
            question=plan.question,
            domain=plan.domain,
            status="submitted",
            budget=b,
            plan=plan,
            workflow_profile=plan.workflow_profile,
        )

    def approve_checkpoint(self, job_id: str, actor: str = "reviewer") -> dict[str, Any]:
        with self._db_lock, self.db_store.transaction() as db:
            row = db.execute("SELECT * FROM research_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                raise ResearchError(f"Unknown job_id: {job_id}")
            db.execute(
                "UPDATE research_jobs SET review_approved = 1, updated_at = ? WHERE job_id = ?",
                (utc_now_iso(), job_id),
            )
            self.db_store.append_audit(db, actor, "review_approved", {"job_id": job_id})
        return {"job_id": job_id, "review_approved": True}

    def request_cancel(self, job_id: str, actor: str = "researcher") -> dict[str, Any]:
        with self._db_lock, self.db_store.transaction() as db:
            row = db.execute("SELECT * FROM research_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                raise ResearchError(f"Unknown job_id: {job_id}")
            db.execute(
                "UPDATE research_jobs SET cancel_requested = 1, status = 'cancelled', "
                "updated_at = ? WHERE job_id = ?",
                (utc_now_iso(), job_id),
            )
            self.db_store.append_audit(db, actor, "job_cancelled", {"job_id": job_id})
        return {"job_id": job_id, "status": "cancelled"}

    def _record_step_telemetry(
        self,
        db: Any,
        job_id: str,
        step_id: str,
        duration_ms: float,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        retries: int = 0,
        status: str = "ok",
        error_code: str | None = None,
    ) -> None:
        db.execute(
            "INSERT INTO step_telemetry(job_id, step_id, duration_ms, tokens_in, tokens_out, "
            "cost_usd, retries, status, error_code, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                job_id,
                step_id,
                round(float(duration_ms), 4),
                int(tokens_in),
                int(tokens_out),
                round(float(cost_usd), 8),
                int(retries),
                status,
                error_code,
                utc_now_iso(),
            ),
        )

    def _ensure_claims_for_job(self, db: Any, job_id: str) -> list[dict[str, Any]]:
        existing = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM claims WHERE job_id = ? ORDER BY claim_id ASC", (job_id,)
            ).fetchall()
        ]
        if existing:
            return existing
        prim_rows = db.execute(
            "SELECT source_id, content, stance, dataset_json FROM sources "
            "WHERE job_id = ? AND is_self_generated = 0",
            (job_id,),
        ).fetchall()
        extracted: list[dict[str, Any]] = []
        for sr in prim_rows:
            ds = json.loads(sr["dataset_json"] or "{}")
            claims = extract_claims(
                source_id=sr["source_id"],
                text=sr["content"],
                dataset=ds,
                declared_stance=sr["stance"],
            )
            for cl in claims:
                db.execute(
                    "INSERT OR REPLACE INTO claims(claim_id, job_id, source_id, statement, "
                    "polarity, numeric_value, metric_name, confidence) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        cl["claim_id"],
                        job_id,
                        cl["source_id"],
                        cl["statement"],
                        cl["polarity"],
                        cl["numeric_value"],
                        cl["metric_name"],
                        float(cl["confidence"]),
                    ),
                )
            extracted.extend(claims)
        return extracted

    def _execute_step(
        self,
        job_id: str,
        step: PlanStep,
        plan_dict: dict[str, Any],
        budget_dict: dict[str, Any],
        workflow_profile: str,
        actor: str,
        started: float,
        usage: dict[str, Any],
        tool_state: dict[str, int],
        completed: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Execute one DAG step, returning an early-return response dict if gated, else None."""
        if (time.monotonic() - started) > float(budget_dict["max_wall_seconds"]):
            raise BudgetExceededError("Job wall-clock deadline exceeded")

        step_t0 = time.monotonic()
        step_id = step.step_id
        kind = step.kind
        max_tokens = int(budget_dict.get("max_tokens", 100_000))
        max_cost_usd = float(budget_dict.get("max_cost_usd", 1.0))
        max_retries = max(0, int(budget_dict.get("max_retries", 2)))

        tokens_in = 0
        tokens_out = 0
        cost_usd = 0.0
        retries_used = 0
        state: dict[str, Any] = {}

        if kind == "acquire_sources":
            with self._db_lock, self.db_store.transaction() as db:
                fresh_job = db.execute(
                    "SELECT cancel_requested FROM research_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if int(fresh_job["cancel_requested"]) == 1:
                    raise ResearchError(f"Job {job_id} cancelled during execution")

                src_rows = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM sources WHERE job_id = ?", (job_id,)
                    ).fetchall()
                ]
                chunk_rows = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM source_chunks WHERE job_id = ? ORDER BY chunk_index ASC",
                        (job_id,),
                    ).fetchall()
                ]
                if not chunk_rows and src_rows:
                    for sr in src_rows:
                        for ch in chunk_source_text(sr["source_id"], sr["content"]):
                            db.execute(
                                "INSERT OR REPLACE INTO source_chunks(chunk_id, source_id, "
                                "job_id, chunk_index, text, sha256, token_count) "
                                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                                (
                                    ch["chunk_id"],
                                    sr["source_id"],
                                    job_id,
                                    int(ch["chunk_index"]),
                                    ch["text"],
                                    ch["sha256"],
                                    int(ch["token_count"]),
                                ),
                            )
                            chunk_rows.append(ch)
                claims = self._ensure_claims_for_job(db, job_id)
                edge_rows = db.execute(
                    "SELECT from_id, to_id FROM citation_edges WHERE job_id = ?", (job_id,)
                ).fetchall()

            retriever = HybridRetriever(chunk_rows)
            highlights = retriever.search(plan_dict["question"], top_k=3) if chunk_rows else []
            contradictions = detect_contradictions(src_rows, claims)
            cycles = detect_citation_cycles([(r["from_id"], r["to_id"]) for r in edge_rows])
            state = {
                "source_count": len(src_rows),
                "chunk_count": len(chunk_rows),
                "claim_count": len(claims),
                "quarantined_injections": sum(int(r["injection_blocked"]) for r in src_rows),
                "contradiction_count": len(contradictions["conflicts"]),
                "has_contradiction": contradictions["has_contradiction"],
                "citation_cycles": cycles,
                "retrieval_highlights": highlights,
            }

        elif kind == "formulate_hypotheses":
            with self._db_lock, self.db_store.transaction() as db:
                fresh_job = db.execute(
                    "SELECT cancel_requested FROM research_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if int(fresh_job["cancel_requested"]) == 1:
                    raise ResearchError(f"Job {job_id} cancelled during execution")
                for h in plan_dict["hypotheses"]:
                    db.execute(
                        "INSERT OR IGNORE INTO hypotheses(hypothesis_id, job_id, statement, "
                        "null_hypothesis, metric, threshold, min_samples, verdict, "
                        "uncertainty_note, evidence_source_ids) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', '', '[]')",
                        (
                            h["hypothesis_id"],
                            job_id,
                            h["statement"],
                            h["null_hypothesis"],
                            h["metric"],
                            float(h["threshold"]),
                            int(h["min_samples"]),
                        ),
                    )
                state = {"hypothesis_count": len(plan_dict["hypotheses"])}

        elif kind == "run_experiments":
            tool_name = str(step.tool_name or "two_sample_ttest")
            with self._db_lock, self.db_store.transaction() as db:
                fresh_job = db.execute(
                    "SELECT cancel_requested FROM research_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if int(fresh_job["cancel_requested"]) == 1:
                    raise ResearchError(f"Job {job_id} cancelled during execution")
                if tool_state["count"] + 1 > int(budget_dict["max_tool_calls"]):
                    raise BudgetExceededError("Exceeded max_tool_calls budget")
                tool_state["count"] += 1

                prim_rows = [
                    {
                        "source_id": r["source_id"],
                        "dataset": json.loads(r["dataset_json"] or "{}"),
                    }
                    for r in db.execute(
                        "SELECT source_id, dataset_json FROM sources "
                        "WHERE job_id = ? AND is_self_generated = 0 "
                        "ORDER BY acquired_at ASC, source_id ASC",
                        (job_id,),
                    ).fetchall()
                ]
                existing_outputs = [
                    json.loads(r["output_json"])
                    for r in db.execute(
                        "SELECT output_json FROM tool_executions "
                        "WHERE job_id = ? AND status = 'ok' ORDER BY created_at ASC, rowid ASC",
                        (job_id,),
                    ).fetchall()
                ]

            adapted_payload, payload_source_ids = _adapt_payload_for_tool(
                tool_name=tool_name,
                primary_sources=prim_rows,
                existing_tool_outputs=existing_outputs,
                step_params=step.params,
            )

            out: dict[str, Any] | None = None
            t0 = time.monotonic()
            for attempt in range(max_retries + 1):
                try:
                    out = run_sandboxed_tool(tool_name, adapted_payload)
                    retries_used = attempt
                    break
                except SecurityPolicyError as exc:
                    dur_ms = round((time.monotonic() - step_t0) * 1000.0, 3)
                    with self._db_lock, self.db_store.transaction() as db:
                        self._record_step_telemetry(
                            db,
                            job_id,
                            step_id,
                            duration_ms=dur_ms,
                            retries=attempt,
                            status="error",
                            error_code=type(exc).__name__,
                        )
                    raise
                except ResearchError as exc:
                    if attempt >= max_retries:
                        dur_ms = round((time.monotonic() - step_t0) * 1000.0, 3)
                        with self._db_lock, self.db_store.transaction() as db:
                            self._record_step_telemetry(
                                db,
                                job_id,
                                step_id,
                                duration_ms=dur_ms,
                                retries=attempt,
                                status="error",
                                error_code=type(exc).__name__,
                            )
                        raise
            assert out is not None
            dur_ms = round((time.monotonic() - t0) * 1000.0, 3)
            exec_id = f"exec_{uuid.uuid4().hex[:10]}"
            args_record = {
                "keys": sorted(adapted_payload.keys()),
                "payload_source_ids": payload_source_ids,
                "adapted_args": adapted_payload,
            }
            with self._db_lock, self.db_store.transaction() as db:
                db.execute(
                    "INSERT INTO tool_executions(exec_id, job_id, step_id, tool_name, "
                    "args_json, output_json, duration_ms, status, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 'ok', ?)",
                    (
                        exec_id,
                        job_id,
                        step_id,
                        tool_name,
                        json.dumps(args_record),
                        json.dumps(out),
                        dur_ms,
                        utc_now_iso(),
                    ),
                )
            state = {"exec_id": exec_id, "output": out}

        elif kind == "claim_analysis":
            with self._db_lock, self.db_store.transaction() as db:
                fresh_job = db.execute(
                    "SELECT cancel_requested FROM research_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if int(fresh_job["cancel_requested"]) == 1:
                    raise ResearchError(f"Job {job_id} cancelled during execution")
                src_rows = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM sources WHERE job_id = ?", (job_id,)
                    ).fetchall()
                ]
                chunk_rows = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM source_chunks WHERE job_id = ? ORDER BY chunk_index ASC",
                        (job_id,),
                    ).fetchall()
                ]
                claims = self._ensure_claims_for_job(db, job_id)
                edge_rows = db.execute(
                    "SELECT from_id, to_id FROM citation_edges WHERE job_id = ?", (job_id,)
                ).fetchall()

            retriever = HybridRetriever(chunk_rows)
            highlights = retriever.search(plan_dict["question"], top_k=5) if chunk_rows else []
            contradictions = detect_contradictions(src_rows, claims)
            cycles = detect_citation_cycles([(r["from_id"], r["to_id"]) for r in edge_rows])
            state = {
                "retrieval_highlights": highlights,
                "claim_count": len(claims),
                "contradictions": contradictions,
                "citation_cycles": cycles,
            }

        elif kind == "analyze_evidence":
            with self._db_lock, self.db_store.transaction() as db:
                fresh_job = db.execute(
                    "SELECT cancel_requested FROM research_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if int(fresh_job["cancel_requested"]) == 1:
                    raise ResearchError(f"Job {job_id} cancelled during execution")
                tool_rows = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM tool_executions "
                        "WHERE job_id = ? AND status = 'ok' "
                        "ORDER BY created_at ASC, rowid ASC",
                        (job_id,),
                    ).fetchall()
                ]
                prim_sources = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM sources WHERE job_id = ? AND is_self_generated = 0",
                        (job_id,),
                    ).fetchall()
                ]
                claims = self._ensure_claims_for_job(db, job_id)

            primary_ids = [r["source_id"] for r in prim_sources]
            contradictions = detect_contradictions(prim_sources, claims)
            has_contradiction = bool(contradictions["has_contradiction"])

            updated_hyps: list[dict[str, Any]] = []
            with self._db_lock, self.db_store.transaction() as db:
                for h in plan_dict["hypotheses"]:
                    tool_out = _match_tool_output_for_hypothesis(h, tool_rows)
                    effect = float(tool_out["effect_size"])
                    p_val = float(tool_out["p_value"])
                    n_samp = int(tool_out["n_samples"])
                    threshold = float(h["threshold"])
                    min_samp = int(h["min_samples"])

                    if n_samp < min_samp or has_contradiction:
                        verdict = "inconclusive"
                        note = (
                            "Inconclusive due to contradicting primary literature and/or "
                            f"insufficient sample size (n={n_samp}, "
                            f"contradictions={has_contradiction})."
                        )
                    elif p_val < 0.05 and effect > threshold:
                        verdict = "supported"
                        note = (
                            "Statistically significant positive effect "
                            f"({effect:.4f}, p={p_val:.4f}) "
                            "with 95% confidence bounds."
                        )
                    else:
                        verdict = "falsified"
                        note = (
                            f"Negative result: failed to reject null (effect={effect:.4f}, "
                            f"p={p_val:.4f} >= 0.05 or <= threshold {threshold:.4f})."
                        )
                    db.execute(
                        "UPDATE hypotheses SET verdict = ?, effect_size = ?, p_value = ?, "
                        "ci_low = ?, ci_high = ?, uncertainty_note = ?, "
                        "evidence_source_ids = ? WHERE hypothesis_id = ? AND job_id = ?",
                        (
                            verdict,
                            effect,
                            p_val,
                            float(tool_out["ci_low"]),
                            float(tool_out["ci_high"]),
                            note,
                            json.dumps(primary_ids),
                            h["hypothesis_id"],
                            job_id,
                        ),
                    )
                    updated_hyps.append(
                        {
                            "hypothesis_id": h["hypothesis_id"],
                            "verdict": verdict,
                            "effect_size": effect,
                            "p_value": p_val,
                            "ci_low": float(tool_out["ci_low"]),
                            "ci_high": float(tool_out["ci_high"]),
                            "uncertainty_note": note,
                        }
                    )

            tool_outputs = [json.loads(r["output_json"]) for r in tool_rows]
            bh_summary: dict[str, Any] | None = None
            if workflow_profile == "deep" and len(tool_outputs) > 1:
                p_vals = [
                    float(out["p_value"]) for out in tool_outputs if out.get("p_value") is not None
                ]
                if p_vals:
                    bh_summary = run_sandboxed_tool(
                        "multiple_testing_correction",
                        {"p_values": p_vals, "alpha": 0.05},
                    )

            synthesis_resp = self.model_provider.generate_structured(
                task_type="synthesize_findings",
                system_prompt=(
                    "Synthesize empirical verdicts, negative results, limitations, and uncertainty."
                ),
                user_prompt=plan_dict["question"],
                context={
                    "domain": plan_dict["domain"],
                    "question": plan_dict["question"],
                    "hypotheses": updated_hyps,
                    "tool_outputs": tool_outputs,
                    "contradictions": contradictions["conflicts"],
                    "sources": [
                        {
                            "source_id": s["source_id"],
                            "title": s["title"],
                            "stance": s["stance"],
                        }
                        for s in prim_sources
                    ],
                },
            )
            tokens_in = int(synthesis_resp.usage.prompt_tokens)
            tokens_out = int(synthesis_resp.usage.completion_tokens)
            cost_usd = float(synthesis_resp.usage.cost_usd)

            state = {
                "analyzed_hypotheses": len(updated_hyps),
                "has_contradiction": has_contradiction,
                "bh_summary": bh_summary,
                "synthesis": synthesis_resp.content,
            }

        elif kind == "review_gate":
            with self._db_lock, self.db_store.transaction() as db:
                fresh_job = db.execute(
                    "SELECT cancel_requested, require_review, review_approved FROM research_jobs "
                    "WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if int(fresh_job["cancel_requested"]) == 1:
                    raise ResearchError(f"Job {job_id} cancelled during execution")
                if int(fresh_job["require_review"]) == 1 and int(fresh_job["review_approved"]) == 0:
                    db.execute(
                        "UPDATE research_jobs SET status = 'awaiting_review', updated_at = ? "
                        "WHERE job_id = ?",
                        (utc_now_iso(), job_id),
                    )
                    self.db_store.append_audit(db, actor, "awaiting_review", {"job_id": job_id})
                    return {
                        "job_id": job_id,
                        "status": "awaiting_review",
                        "completed_steps": list(completed.keys()),
                    }
            state = {"review_approved": True}

        elif kind == "independent_verify":
            with self._db_lock, self.db_store.transaction() as db:
                fresh_job = db.execute(
                    "SELECT cancel_requested FROM research_jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if int(fresh_job["cancel_requested"]) == 1:
                    raise ResearchError(f"Job {job_id} cancelled during execution")
                src_rows = [
                    dict(r)
                    for r in db.execute(
                        "SELECT source_id, title, origin, sha256, stance "
                        "FROM sources WHERE job_id = ? AND is_self_generated = 0",
                        (job_id,),
                    ).fetchall()
                ]
                hyp_rows = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM hypotheses WHERE job_id = ?", (job_id,)
                    ).fetchall()
                ]
                exec_rows = [
                    {
                        "exec_id": r["exec_id"],
                        "tool_name": r["tool_name"],
                        "output": json.loads(r["output_json"]),
                    }
                    for r in db.execute(
                        "SELECT * FROM tool_executions WHERE job_id = ? AND status = 'ok' "
                        "ORDER BY created_at ASC, rowid ASC",
                        (job_id,),
                    ).fetchall()
                ]
                claims = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM claims WHERE job_id = ? ORDER BY claim_id ASC", (job_id,)
                    ).fetchall()
                ]
                chunk_rows = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM source_chunks WHERE job_id = ? ORDER BY chunk_index ASC",
                        (job_id,),
                    ).fetchall()
                ]
                telem_rows = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM step_telemetry WHERE job_id = ? ORDER BY telemetry_id ASC",
                        (job_id,),
                    ).fetchall()
                ]

            contradictions = detect_contradictions(src_rows, claims)
            highlights: list[dict[str, Any]] = []
            for st in completed.values():
                if isinstance(st, dict) and st.get("retrieval_highlights"):
                    highlights = list(st["retrieval_highlights"])
                    break
            if not highlights and chunk_rows:
                highlights = HybridRetriever(chunk_rows).search(plan_dict["question"], top_k=5)

            neg_notes = [
                h["uncertainty_note"]
                for h in hyp_rows
                if h["verdict"] in {"falsified", "inconclusive"}
            ]
            if (
                any(r["stance"] == "contradicting" for r in src_rows)
                or contradictions["has_contradiction"]
            ):
                neg_notes.append(
                    "Contradicting primary sources or claim polarity conflicts detected in corpus."
                )

            telemetry_summary = {
                "step_count": len(telem_rows) + 1,
                "total_duration_ms": round(sum(float(t["duration_ms"]) for t in telem_rows), 3),
                "total_tokens_in": sum(int(t["tokens_in"]) for t in telem_rows),
                "total_tokens_out": sum(int(t["tokens_out"]) for t in telem_rows),
                "total_cost_usd": round(sum(float(t["cost_usd"]) for t in telem_rows), 8),
                "total_retries": sum(int(t["retries"]) for t in telem_rows),
            }

            candidate_report = {
                "job_id": job_id,
                "question": plan_dict["question"],
                "hypotheses": hyp_rows,
                "citations": [
                    {
                        "source_id": r["source_id"],
                        "title": r["title"],
                        "origin": r["origin"],
                        "sha256": r["sha256"],
                        "stance": r["stance"],
                    }
                    for r in src_rows
                ],
                "tool_outputs": exec_rows,
                "claims": claims,
                "contradictions": contradictions,
                "retrieval_highlights": highlights,
                "telemetry_summary": telemetry_summary,
                "negative_results_summary": " ".join(neg_notes),
                "uncertainty_summary": "; ".join(h["uncertainty_note"] for h in hyp_rows),
                "workflow_profile": workflow_profile,
                "budget_usage": dict(usage),
            }
            state = {"candidate_report": candidate_report}

        else:
            raise ResearchError(f"Unsupported plan step kind: {kind!r}")

        step_dur_ms = round((time.monotonic() - step_t0) * 1000.0, 3)

        with self._db_lock, self.db_store.transaction() as db:
            new_tokens_in = int(usage.get("tokens_in", 0)) + tokens_in
            new_tokens_out = int(usage.get("tokens_out", 0)) + tokens_out
            new_total_tokens = new_tokens_in + new_tokens_out
            new_cost = round(float(usage.get("cost_usd", 0.0)) + cost_usd, 8)
            if new_total_tokens > max_tokens:
                raise BudgetExceededError(
                    f"Token usage {new_total_tokens} exceeds max_tokens={max_tokens}"
                )
            if new_cost > max_cost_usd:
                raise BudgetExceededError(
                    f"Cost ${new_cost:.6f} exceeds max_cost_usd=${max_cost_usd:.6f}"
                )

            usage["steps_executed"] = int(usage.get("steps_executed", 0)) + 1
            usage["tool_calls"] = tool_state["count"]
            usage["tokens_in"] = new_tokens_in
            usage["tokens_out"] = new_tokens_out
            usage["total_tokens"] = new_total_tokens
            usage["cost_usd"] = new_cost
            usage["retries"] = int(usage.get("retries", 0)) + retries_used
            usage["wall_seconds"] = round(time.monotonic() - started, 4)

            self._record_step_telemetry(
                db,
                job_id,
                step_id,
                duration_ms=step_dur_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost_usd,
                retries=retries_used,
                status="ok",
            )
            db.execute(
                "INSERT INTO job_checkpoints(job_id, step_id, step_index, status, state_json, "
                "created_at) VALUES (?, ?, ?, 'done', ?, ?) "
                "ON CONFLICT(job_id, step_id) DO UPDATE "
                "SET status='done', state_json=excluded.state_json",
                (job_id, step_id, int(step.step_index), json.dumps(state), utc_now_iso()),
            )
            db.execute(
                "UPDATE research_jobs SET status = 'running', budget_usage_json = ?, "
                "updated_at = ? WHERE job_id = ?",
                (json.dumps(usage), utc_now_iso(), job_id),
            )
            completed[step_id] = state

        return None

    def run_job(
        self,
        job_id: str,
        actor: str = "researcher",
        stop_after_step: str | None = None,
        extra_sources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run or resume a research job along its topological DAG waves from checkpoints."""
        started = time.monotonic()
        with self._db_lock, self.db_store.transaction() as db:
            job_row = db.execute(
                "SELECT * FROM research_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if not job_row:
                raise ResearchError(f"Unknown job_id: {job_id}")
            if int(job_row["cancel_requested"]) == 1:
                raise ResearchError(f"Job {job_id} has been cancelled")
            budget_dict = json.loads(job_row["budget_json"])
            plan_dict = json.loads(job_row["plan_json"])
            workflow_profile = str(
                job_row["workflow_profile"]
                if "workflow_profile" in job_row.keys()
                else plan_dict.get("workflow_profile", "standard")
            )
            usage = json.loads(
                (job_row["budget_usage_json"] if "budget_usage_json" in job_row.keys() else "{}")
                or "{}"
            )
            done_rows = db.execute(
                "SELECT step_id, state_json FROM job_checkpoints "
                "WHERE job_id = ? AND status = 'done' "
                "ORDER BY step_index ASC",
                (job_id,),
            ).fetchall()
            completed = {r["step_id"]: json.loads(r["state_json"]) for r in done_rows}
            tool_count = db.execute(
                "SELECT COUNT(*) FROM tool_executions WHERE job_id = ?", (job_id,)
            ).fetchone()[0]

            if extra_sources:
                cur_sources = db.execute(
                    "SELECT COUNT(*) FROM sources WHERE job_id = ?", (job_id,)
                ).fetchone()[0]
                if len(extra_sources) + cur_sources > int(budget_dict["max_sources"]):
                    raise BudgetExceededError("Extra sources exceed configured max_sources budget")
                now = utc_now_iso()
                inserted_extra: list[dict[str, Any]] = []
                ref_lookup: dict[str, str] = {}
                for s in extra_sources:
                    sid = str(s.get("source_id") or f"src_{uuid.uuid4().hex[:10]}")
                    title = str(s["title"])
                    ref_lookup[sid] = sid
                    ref_lookup[title] = sid
                    refs = _normalize_inline_refs(
                        s.get("references") or s.get("citations") or s.get("cites")
                    )
                    db.execute(
                        "INSERT INTO sources(source_id, job_id, title, origin, sha256, stance, "
                        "is_self_generated, injection_blocked, content, dataset_json, "
                        "metadata_json, acquired_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            sid,
                            job_id,
                            title,
                            s["origin"],
                            s["sha256"],
                            s.get("stance", "neutral"),
                            int(bool(s.get("is_self_generated", False))),
                            1 if s.get("injection_flags") else 0,
                            s["content"],
                            json.dumps(s.get("dataset", {})),
                            json.dumps(s.get("metadata", {})),
                            now,
                        ),
                    )
                    inserted_extra.append(
                        {"source_id": sid, "content": s["content"], "references": refs}
                    )
                self._persist_source_chunks_and_edges(db, job_id, inserted_extra, ref_lookup)

        usage.setdefault("steps_executed", len(completed))
        usage.setdefault("tool_calls", int(tool_count))
        usage.setdefault("tokens_in", 0)
        usage.setdefault("tokens_out", 0)
        usage.setdefault("total_tokens", 0)
        usage.setdefault("cost_usd", 0.0)
        usage.setdefault("retries", 0)
        usage.setdefault("wall_seconds", 0.0)
        tool_state = {"count": int(tool_count)}

        plan_steps = [
            PlanStep(
                step_id=s["step_id"],
                step_index=int(s["step_index"]),
                kind=s["kind"],
                description=s["description"],
                depends_on=tuple(s.get("depends_on", ())),
                tool_name=s.get("tool_name"),
                branch_id=s.get("branch_id", "main"),
                parallel_group=s.get("parallel_group"),
                timeout_seconds=float(s.get("timeout_seconds", 30.0)),
                max_retries=int(s.get("max_retries", 1)),
                params=dict(s.get("params") or {}),
            )
            for s in plan_dict["steps"]
        ]
        waves = topological_waves(plan_steps)

        def _pause_response(step_id: str) -> dict[str, Any]:
            with self._db_lock, self.db_store.transaction() as db:
                db.execute(
                    "UPDATE research_jobs SET status = 'paused_checkpoint', updated_at = ? "
                    "WHERE job_id = ?",
                    (utc_now_iso(), job_id),
                )
                self.db_store.append_audit(
                    db, actor, "paused_checkpoint", {"job_id": job_id, "step_id": step_id}
                )
            return {
                "job_id": job_id,
                "status": "paused_checkpoint",
                "completed_steps": list(completed.keys()),
            }

        for wave in waves:
            if (time.monotonic() - started) > float(budget_dict["max_wall_seconds"]):
                raise BudgetExceededError("Job wall-clock deadline exceeded")

            pending_steps = [s for s in wave if s.step_id not in completed]
            if not pending_steps:
                if stop_after_step and any(s.step_id == stop_after_step for s in wave):
                    return {
                        "job_id": job_id,
                        "status": "paused_checkpoint",
                        "completed_steps": list(completed.keys()),
                    }
                continue

            stop_in_wave = bool(
                stop_after_step and any(s.step_id == stop_after_step for s in pending_steps)
            )
            if len(pending_steps) > 1 and not stop_in_wave:
                with ThreadPoolExecutor(max_workers=min(4, len(pending_steps))) as pool:
                    futures = [
                        pool.submit(
                            self._execute_step,
                            job_id,
                            step,
                            plan_dict,
                            budget_dict,
                            workflow_profile,
                            actor,
                            started,
                            usage,
                            tool_state,
                            completed,
                        )
                        for step in pending_steps
                    ]
                    early_resp: dict[str, Any] | None = None
                    for fut in as_completed(futures):
                        res = fut.result()
                        if res is not None and early_resp is None:
                            early_resp = res
                    if early_resp is not None:
                        return early_resp
            else:
                for step in wave:
                    if step.step_id in completed:
                        if stop_after_step == step.step_id:
                            return {
                                "job_id": job_id,
                                "status": "paused_checkpoint",
                                "completed_steps": list(completed.keys()),
                            }
                        continue
                    early_resp = self._execute_step(
                        job_id,
                        step,
                        plan_dict,
                        budget_dict,
                        workflow_profile,
                        actor,
                        started,
                        usage,
                        tool_state,
                        completed,
                    )
                    if early_resp is not None:
                        return early_resp
                    if stop_after_step == step.step_id:
                        return _pause_response(step.step_id)

        verify_step_id = next(
            (s.step_id for s in plan_steps if s.kind == "independent_verify"),
            "step_6_independent_verify",
        )
        candidate = completed[verify_step_id]["candidate_report"]
        verification = self.verifier.verify_report(self.db_store, job_id, candidate)
        final_status = "completed" if verification.passed else "verification_failed"

        with self._db_lock, self.db_store.transaction() as db:
            telem_rows = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM step_telemetry WHERE job_id = ? ORDER BY telemetry_id ASC",
                    (job_id,),
                ).fetchall()
            ]
            telemetry_summary = {
                "step_count": len(telem_rows),
                "total_duration_ms": round(sum(float(t["duration_ms"]) for t in telem_rows), 3),
                "total_tokens_in": sum(int(t["tokens_in"]) for t in telem_rows),
                "total_tokens_out": sum(int(t["tokens_out"]) for t in telem_rows),
                "total_cost_usd": round(sum(float(t["cost_usd"]) for t in telem_rows), 8),
                "total_retries": sum(int(t["retries"]) for t in telem_rows),
            }
            usage["wall_seconds"] = round(time.monotonic() - started, 4)

            report = ResearchReport(
                job_id=job_id,
                question=candidate["question"],
                status=final_status,
                hypotheses=candidate["hypotheses"],
                citations=candidate["citations"],
                tool_outputs=candidate["tool_outputs"],
                negative_results_summary=candidate["negative_results_summary"],
                uncertainty_summary=candidate["uncertainty_summary"],
                verification=verification,
                completed_steps=list(completed.keys()),
                claims=candidate.get("claims", []),
                contradictions=candidate.get("contradictions", {}),
                retrieval_highlights=candidate.get("retrieval_highlights", []),
                telemetry_summary=telemetry_summary,
                workflow_profile=workflow_profile,
                budget_usage=dict(usage),
            )
            db.execute(
                "INSERT OR REPLACE INTO reports"
                "(job_id, report_json, verification_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    job_id,
                    json.dumps(report.to_dict()),
                    json.dumps(verification.to_dict()),
                    utc_now_iso(),
                ),
            )
            db.execute(
                "UPDATE research_jobs SET status = ?, budget_usage_json = ?, "
                "updated_at = ? WHERE job_id = ?",
                (final_status, json.dumps(usage), utc_now_iso(), job_id),
            )
            self.db_store.append_audit(
                db,
                actor,
                "job_verified",
                {
                    "job_id": job_id,
                    "passed": verification.passed,
                    "rubric_score": verification.rubric_score,
                },
            )
        return report.to_dict()

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent research jobs ordered by creation time descending."""
        with self._db_lock, self.db_store.transaction() as db:
            rows = db.execute(
                "SELECT * FROM research_jobs ORDER BY created_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        jobs: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            jobs.append(
                {
                    "job_id": d["job_id"],
                    "question": d["question"],
                    "domain": d["domain"],
                    "status": d["status"],
                    "workflow_profile": d.get("workflow_profile", "standard"),
                    "require_review": bool(d["require_review"]),
                    "review_approved": bool(d["review_approved"]),
                    "cancel_requested": bool(d["cancel_requested"]),
                    "created_by": d["created_by"],
                    "created_at": d["created_at"],
                    "updated_at": d["updated_at"],
                    "budget": json.loads(d["budget_json"]),
                    "budget_usage": json.loads(d.get("budget_usage_json") or "{}"),
                }
            )
        return jobs

    def get_job_details(self, job_id: str) -> dict[str, Any]:
        """Return full persisted job state, sources, claims, hypotheses, tools, and report."""
        with self._db_lock, self.db_store.transaction() as db:
            job_row = db.execute(
                "SELECT * FROM research_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if not job_row:
                raise ResearchError(f"Unknown job_id: {job_id}")
            job = dict(job_row)
            checkpoints = [
                {
                    "step_id": r["step_id"],
                    "step_index": r["step_index"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                }
                for r in db.execute(
                    "SELECT step_id, step_index, status, created_at FROM job_checkpoints "
                    "WHERE job_id = ? ORDER BY step_index ASC",
                    (job_id,),
                ).fetchall()
            ]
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
                    "SELECT * FROM sources WHERE job_id = ? "
                    "ORDER BY acquired_at ASC, source_id ASC",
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
                    "SELECT * FROM citation_edges WHERE job_id = ? ORDER BY edge_id ASC",
                    (job_id,),
                ).fetchall()
            ]
            hypotheses = [
                {
                    **dict(r),
                    "evidence_source_ids": json.loads(r["evidence_source_ids"] or "[]"),
                }
                for r in db.execute(
                    "SELECT * FROM hypotheses WHERE job_id = ? ORDER BY hypothesis_id ASC",
                    (job_id,),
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
                    "SELECT * FROM tool_executions WHERE job_id = ? "
                    "ORDER BY created_at ASC, rowid ASC",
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
            rep_row = db.execute(
                "SELECT report_json, verification_json FROM reports WHERE job_id = ?",
                (job_id,),
            ).fetchone()

        return {
            "job_id": job["job_id"],
            "question": job["question"],
            "domain": job["domain"],
            "status": job["status"],
            "workflow_profile": job.get("workflow_profile", "standard"),
            "require_review": bool(job["require_review"]),
            "review_approved": bool(job["review_approved"]),
            "cancel_requested": bool(job["cancel_requested"]),
            "created_by": job["created_by"],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
            "budget": json.loads(job["budget_json"]),
            "budget_usage": json.loads(job.get("budget_usage_json") or "{}"),
            "plan": json.loads(job["plan_json"]),
            "checkpoints": checkpoints,
            "sources": sources,
            "claims": claims,
            "citation_edges": citation_edges,
            "hypotheses": hypotheses,
            "tool_executions": tool_executions,
            "telemetry": telemetry,
            "report": json.loads(rep_row["report_json"]) if rep_row else None,
            "verification": json.loads(rep_row["verification_json"]) if rep_row else None,
        }

    def get_job_telemetry(self, job_id: str) -> dict[str, Any]:
        """Return step-level execution telemetry and aggregate usage for a job."""
        with self._db_lock, self.db_store.transaction() as db:
            job_row = db.execute(
                "SELECT budget_usage_json FROM research_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if not job_row:
                raise ResearchError(f"Unknown job_id: {job_id}")
            rows = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM step_telemetry WHERE job_id = ? ORDER BY telemetry_id ASC",
                    (job_id,),
                ).fetchall()
            ]
        return {
            "job_id": job_id,
            "budget_usage": json.loads(job_row["budget_usage_json"] or "{}"),
            "steps": rows,
            "summary": {
                "step_count": len(rows),
                "total_duration_ms": round(sum(float(r["duration_ms"]) for r in rows), 3),
                "total_tokens_in": sum(int(r["tokens_in"]) for r in rows),
                "total_tokens_out": sum(int(r["tokens_out"]) for r in rows),
                "total_cost_usd": round(sum(float(r["cost_usd"]) for r in rows), 8),
                "total_retries": sum(int(r["retries"]) for r in rows),
            },
        }

    def get_job_events(self, job_id: str) -> list[dict[str, Any]]:
        """Return chronological checkpoint, telemetry, and audit events for a job."""
        with self._db_lock, self.db_store.transaction() as db:
            job_row = db.execute(
                "SELECT job_id, status FROM research_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if not job_row:
                raise ResearchError(f"Unknown job_id: {job_id}")
            checkpoints = db.execute(
                "SELECT step_id, step_index, status, created_at FROM job_checkpoints "
                "WHERE job_id = ? ORDER BY step_index ASC",
                (job_id,),
            ).fetchall()
            telemetry = db.execute(
                "SELECT step_id, duration_ms, tokens_in, tokens_out, cost_usd, retries, "
                "status, error_code, created_at FROM step_telemetry "
                "WHERE job_id = ? ORDER BY telemetry_id ASC",
                (job_id,),
            ).fetchall()
            audits = db.execute(
                "SELECT seq, ts, actor, action, payload_json FROM audit_log ORDER BY seq ASC"
            ).fetchall()

        events: list[dict[str, Any]] = []
        for cp in checkpoints:
            events.append(
                {
                    "type": "checkpoint",
                    "ts": cp["created_at"],
                    "data": {
                        "job_id": job_id,
                        "step_id": cp["step_id"],
                        "step_index": cp["step_index"],
                        "status": cp["status"],
                    },
                }
            )
        for tm in telemetry:
            events.append(
                {
                    "type": "telemetry",
                    "ts": tm["created_at"],
                    "data": {
                        "job_id": job_id,
                        "step_id": tm["step_id"],
                        "duration_ms": tm["duration_ms"],
                        "tokens_in": tm["tokens_in"],
                        "tokens_out": tm["tokens_out"],
                        "cost_usd": tm["cost_usd"],
                        "retries": tm["retries"],
                        "status": tm["status"],
                        "error_code": tm["error_code"],
                    },
                }
            )
        for au in audits:
            payload = json.loads(au["payload_json"] or "{}")
            if payload.get("job_id") == job_id:
                events.append(
                    {
                        "type": "audit",
                        "ts": au["ts"],
                        "data": {
                            "seq": au["seq"],
                            "actor": au["actor"],
                            "action": au["action"],
                            "payload": payload,
                        },
                    }
                )
        events.sort(key=lambda e: str(e.get("ts") or ""))
        return events
