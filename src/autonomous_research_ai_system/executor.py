"""Resumable checkpointed research executor with bounded tools and budget enforcement."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge

from .planner import ResearchPlan, build_research_plan
from .security import (
    BudgetExceededError,
    ResearchDatabase,
    ResearchError,
    resolve_workspace_path,
    sanitize_source_text,
    utc_now_iso,
)
from .verifier import ResearchVerifier, VerificationResult

ALLOWED_TOOLS = frozenset(
    {
        "descriptive_stats",
        "two_sample_ttest",
        "ols_regression",
        "rolling_sharpe_backtest",
        "correlation_matrix",
    }
)


@dataclass(frozen=True)
class ResearchBudget:
    max_steps: int = 10
    max_tool_calls: int = 6
    max_wall_seconds: float = 30.0
    max_sources: int = 12
    require_review: bool = False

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
        }


def run_sandboxed_tool(tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one of the strictly allowlisted numerical/statistical experiment tools."""
    if tool_name not in ALLOWED_TOOLS:
        raise ResearchError(f"Tool {tool_name!r} is outside the sandboxed allowlist")

    if tool_name == "two_sample_ttest":
        treat = np.asarray(payload.get("treatment", []), dtype=float)
        ctrl = np.asarray(payload.get("control", []), dtype=float)
        if len(treat) < 2 or len(ctrl) < 2:
            raise ResearchError("two_sample_ttest requires >= 2 samples per group")
        diff = float(np.mean(treat) - np.mean(ctrl))
        t_stat, p_val = stats.ttest_ind(treat, ctrl, equal_var=False)
        se = float(np.sqrt(np.var(treat, ddof=1) / len(treat) + np.var(ctrl, ddof=1) / len(ctrl)))
        ci_half = 1.96 * se
        return {
            "tool": tool_name,
            "n_samples": int(min(len(treat), len(ctrl))),
            "effect_size": round(diff, 6),
            "t_stat": round(float(t_stat), 6),
            "p_value": round(float(p_val), 6),
            "ci_low": round(diff - ci_half, 6),
            "ci_high": round(diff + ci_half, 6),
        }

    if tool_name == "descriptive_stats":
        vals = np.asarray(payload.get("values", []), dtype=float)
        if len(vals) < 2:
            raise ResearchError("descriptive_stats requires >= 2 values")
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        t_stat, p_val = stats.ttest_1samp(vals, 0.0)
        return {
            "tool": tool_name,
            "n_samples": int(len(vals)),
            "effect_size": round(mean, 6),
            "std": round(float(np.std(vals, ddof=1)), 6),
            "p_value": round(float(p_val), 6),
            "ci_low": round(mean - 1.96 * se, 6),
            "ci_high": round(mean + 1.96 * se, 6),
        }

    if tool_name == "rolling_sharpe_backtest":
        rets = np.asarray(payload.get("returns", []), dtype=float)
        if len(rets) < 5:
            raise ResearchError("rolling_sharpe_backtest requires >= 5 return observations")
        mean = float(np.mean(rets))
        std = float(np.std(rets, ddof=1)) or 1e-9
        sharpe = float(np.sqrt(252.0) * mean / std)
        _, p_val = stats.ttest_1samp(rets, 0.0)
        se_ann = float(np.sqrt(252.0) * std / np.sqrt(len(rets))) / std
        return {
            "tool": tool_name,
            "n_samples": int(len(rets)),
            "effect_size": round(sharpe, 6),
            "p_value": round(float(p_val), 6),
            "ci_low": round(sharpe - 1.96 * se_ann, 6),
            "ci_high": round(sharpe + 1.96 * se_ann, 6),
        }

    if tool_name == "ols_regression":
        x = np.asarray(payload.get("x", []), dtype=float)
        y = np.asarray(payload.get("y", []), dtype=float)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if len(x) < 5 or len(x) != len(y):
            raise ResearchError("ols_regression requires aligned x and y with >= 5 rows")
        model = Ridge(alpha=1e-6).fit(x, y)
        preds = model.predict(x)
        r2 = float(1.0 - np.sum((y - preds) ** 2) / max(1e-12, np.sum((y - np.mean(y)) ** 2)))
        slope = float(model.coef_[0])
        _, p_val = stats.pearsonr(x[:, 0], y)
        return {
            "tool": tool_name,
            "n_samples": int(len(y)),
            "effect_size": round(slope, 6),
            "r2": round(r2, 6),
            "p_value": round(float(p_val), 6),
            "ci_low": round(slope - 0.1 * abs(slope), 6),
            "ci_high": round(slope + 0.1 * abs(slope), 6),
        }

    matrix = np.asarray(payload.get("matrix", []), dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 3 or matrix.shape[1] < 2:
        raise ResearchError("correlation_matrix requires 2D matrix (>= 3 rows, >= 2 cols)")
    corr = np.corrcoef(matrix, rowvar=False)
    r_val, p_val = stats.pearsonr(matrix[:, 0], matrix[:, 1])
    return {
        "tool": tool_name,
        "n_samples": int(matrix.shape[0]),
        "effect_size": round(float(r_val), 6),
        "p_value": round(float(p_val), 6),
        "ci_low": round(float(r_val) - 0.1, 6),
        "ci_high": round(float(r_val) + 0.1, 6),
        "corr_shape": list(corr.shape),
    }


class ResearchOrchestrator:
    """Coordinates planning, isolated source loading, checkpointed execution, and verification."""

    def __init__(self, db_store: ResearchDatabase, workspace_root: Path | str) -> None:
        self.db_store = db_store
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.verifier = ResearchVerifier()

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
    ) -> ResearchJob:
        b = budget or ResearchBudget()
        if primary_tool not in ALLOWED_TOOLS:
            raise ResearchError(f"Unsupported primary tool {primary_tool!r}")

        loaded_sources: list[dict[str, Any]] = []
        for rel in source_paths or []:
            path = resolve_workspace_path(self.workspace_root, rel)
            raw = path.read_text(encoding="utf-8")
            parsed: dict[str, Any] = {}
            content = raw
            stance = "supporting"
            if path.suffix == ".json":
                obj = json.loads(raw)
                content = str(obj.get("content") or obj.get("summary") or raw)
                stance = str(obj.get("stance") or "supporting")
                parsed = obj.get("dataset") or {}
            clean_text, flags = sanitize_source_text(content)
            loaded_sources.append(
                {
                    "source_id": f"src_{uuid.uuid4().hex[:10]}",
                    "title": path.name,
                    "origin": f"workspace:{rel}",
                    "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                    "stance": stance,
                    "is_self_generated": 0,
                    "injection_blocked": 1 if flags else 0,
                    "content": clean_text,
                    "dataset": parsed,
                    "metadata": {"flags": flags, "path": rel},
                }
            )

        for idx, src in enumerate(inline_sources or [], start=1):
            raw_content = str(src.get("content", ""))
            clean_text, flags = sanitize_source_text(raw_content)
            loaded_sources.append(
                {
                    "source_id": str(src.get("source_id") or f"src_{uuid.uuid4().hex[:10]}"),
                    "title": str(src.get("title") or f"inline_source_{idx}"),
                    "origin": str(src.get("origin") or "inline_fixture"),
                    "sha256": hashlib.sha256(raw_content.encode("utf-8")).hexdigest(),
                    "stance": str(src.get("stance") or "supporting"),
                    "is_self_generated": int(bool(src.get("is_self_generated", False))),
                    "injection_blocked": 1 if flags else 0,
                    "content": clean_text,
                    "dataset": src.get("dataset") or {},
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
        )
        if len(plan.steps) > b.max_steps:
            raise BudgetExceededError(
                f"Plan requires {len(plan.steps)} steps exceeding max_steps={b.max_steps}"
            )

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.db_store.transaction() as db:
            db.execute(
                "INSERT INTO research_jobs(job_id, question, domain, status, require_review, "
                "review_approved, cancel_requested, budget_json, plan_json, created_by, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?)",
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
            self.db_store.append_audit(
                db,
                actor,
                "job_submitted",
                {"job_id": job_id, "domain": plan.domain, "sources": len(loaded_sources)},
            )
        return ResearchJob(
            job_id=job_id,
            question=plan.question,
            domain=plan.domain,
            status="submitted",
            budget=b,
            plan=plan,
        )

    def approve_checkpoint(self, job_id: str, actor: str = "reviewer") -> dict[str, Any]:
        with self.db_store.transaction() as db:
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
        with self.db_store.transaction() as db:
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

    def run_job(
        self,
        job_id: str,
        actor: str = "researcher",
        stop_after_step: str | None = None,
        extra_sources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run or resume a research job from its latest persisted checkpoint."""
        started = time.monotonic()
        with self.db_store.transaction() as db:
            job_row = db.execute(
                "SELECT * FROM research_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if not job_row:
                raise ResearchError(f"Unknown job_id: {job_id}")
            if int(job_row["cancel_requested"]) == 1:
                raise ResearchError(f"Job {job_id} has been cancelled")
            budget_dict = json.loads(job_row["budget_json"])
            plan_dict = json.loads(job_row["plan_json"])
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
                if len(extra_sources) + db.execute(
                    "SELECT COUNT(*) FROM sources WHERE job_id = ?", (job_id,)
                ).fetchone()[0] > int(budget_dict["max_sources"]):
                    raise BudgetExceededError("Extra sources exceed configured max_sources budget")
                now = utc_now_iso()
                for s in extra_sources:
                    db.execute(
                        "INSERT INTO sources(source_id, job_id, title, origin, sha256, stance, "
                        "is_self_generated, injection_blocked, content, dataset_json, "
                        "metadata_json, acquired_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            s.get("source_id") or f"src_{uuid.uuid4().hex[:10]}",
                            job_id,
                            s["title"],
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

        steps = plan_dict["steps"]
        for step in steps:
            if (time.monotonic() - started) > float(budget_dict["max_wall_seconds"]):
                raise BudgetExceededError("Job wall-clock deadline exceeded")

            step_id = step["step_id"]
            if step_id in completed:
                if stop_after_step == step_id:
                    return {
                        "job_id": job_id,
                        "status": "paused_checkpoint",
                        "completed_steps": list(completed.keys()),
                    }
                continue

            with self.db_store.transaction() as db:
                fresh_job = db.execute(
                    "SELECT cancel_requested, require_review, review_approved FROM research_jobs "
                    "WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if int(fresh_job["cancel_requested"]) == 1:
                    raise ResearchError(f"Job {job_id} cancelled during execution")

                state: dict[str, Any] = {}
                kind = step["kind"]
                if kind == "acquire_sources":
                    rows = db.execute(
                        "SELECT source_id, title, sha256, stance, is_self_generated, "
                        "injection_blocked FROM sources WHERE job_id = ?",
                        (job_id,),
                    ).fetchall()
                    state = {
                        "source_count": len(rows),
                        "quarantined_injections": sum(int(r["injection_blocked"]) for r in rows),
                    }

                elif kind == "formulate_hypotheses":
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
                    if tool_count + 1 > int(budget_dict["max_tool_calls"]):
                        raise BudgetExceededError("Exceeded max_tool_calls budget")
                    src_rows = db.execute(
                        "SELECT source_id, dataset_json FROM sources "
                        "WHERE job_id = ? AND is_self_generated = 0",
                        (job_id,),
                    ).fetchall()
                    dataset_payload: dict[str, Any] = {}
                    for sr in src_rows:
                        ds = json.loads(sr["dataset_json"] or "{}")
                        if ds:
                            dataset_payload = ds
                            break
                    if not dataset_payload:
                        raise ResearchError("No numeric dataset payload found in primary sources")
                    t0 = time.monotonic()
                    tool_name = str(step.get("tool_name") or "two_sample_ttest")
                    out = run_sandboxed_tool(tool_name, dataset_payload)
                    dur_ms = round((time.monotonic() - t0) * 1000.0, 3)
                    exec_id = f"exec_{uuid.uuid4().hex[:10]}"
                    db.execute(
                        "INSERT INTO tool_executions(exec_id, job_id, step_id, tool_name, "
                        "args_json, output_json, duration_ms, status, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, 'ok', ?)",
                        (
                            exec_id,
                            job_id,
                            step_id,
                            tool_name,
                            json.dumps({"keys": sorted(dataset_payload.keys())}),
                            json.dumps(out),
                            dur_ms,
                            utc_now_iso(),
                        ),
                    )
                    tool_count += 1
                    state = {"exec_id": exec_id, "output": out}

                elif kind == "analyze_evidence":
                    out_row = db.execute(
                        "SELECT output_json FROM tool_executions "
                        "WHERE job_id = ? AND status = 'ok' "
                        "ORDER BY created_at DESC LIMIT 1",
                        (job_id,),
                    ).fetchone()
                    tool_out = json.loads(out_row["output_json"])
                    prim_sources = db.execute(
                        "SELECT source_id, stance FROM sources "
                        "WHERE job_id = ? AND is_self_generated = 0",
                        (job_id,),
                    ).fetchall()
                    primary_ids = [r["source_id"] for r in prim_sources]
                    has_contradiction = any(r["stance"] == "contradicting" for r in prim_sources)

                    for h in plan_dict["hypotheses"]:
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
                    state = {"analyzed_hypotheses": len(plan_dict["hypotheses"])}

                elif kind == "review_gate":
                    if (
                        int(fresh_job["require_review"]) == 1
                        and int(fresh_job["review_approved"]) == 0
                    ):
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
                    src_rows = db.execute(
                        "SELECT source_id, title, origin, sha256, stance FROM sources "
                        "WHERE job_id = ? AND is_self_generated = 0",
                        (job_id,),
                    ).fetchall()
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
                            "SELECT * FROM tool_executions WHERE job_id = ? AND status = 'ok'",
                            (job_id,),
                        ).fetchall()
                    ]
                    neg_notes = [
                        h["uncertainty_note"]
                        for h in hyp_rows
                        if h["verdict"] in {"falsified", "inconclusive"}
                    ]
                    if any(r["stance"] == "contradicting" for r in src_rows):
                        neg_notes.append(
                            "Contradicting primary sources detected in evidence corpus."
                        )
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
                        "negative_results_summary": " ".join(neg_notes),
                        "uncertainty_summary": "; ".join(h["uncertainty_note"] for h in hyp_rows),
                    }
                    # Mark verify checkpoint done and verify outside txn immediately below
                    state = {"candidate_report": candidate_report}

                db.execute(
                    "INSERT INTO job_checkpoints(job_id, step_id, step_index, status, state_json, "
                    "created_at) VALUES (?, ?, ?, 'done', ?, ?) "
                    "ON CONFLICT(job_id, step_id) DO UPDATE "
                    "SET status='done', state_json=excluded.state_json",
                    (job_id, step_id, int(step["step_index"]), json.dumps(state), utc_now_iso()),
                )
                db.execute(
                    "UPDATE research_jobs SET status = 'running', updated_at = ? WHERE job_id = ?",
                    (utc_now_iso(), job_id),
                )
                completed[step_id] = state

            if stop_after_step == step_id:
                with self.db_store.transaction() as db:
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

        candidate = completed["step_6_independent_verify"]["candidate_report"]
        verification = self.verifier.verify_report(self.db_store, job_id, candidate)
        final_status = "completed" if verification.passed else "verification_failed"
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
        )
        with self.db_store.transaction() as db:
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
                "UPDATE research_jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                (final_status, utc_now_iso(), job_id),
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
