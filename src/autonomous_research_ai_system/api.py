"""FastAPI HTTP API with RBAC enforcement and Research Workbench UI."""

from __future__ import annotations

import inspect
import json
import os
import sqlite3
from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import verifier as _verifier_mod
from .executor import ResearchBudget, ResearchOrchestrator
from .security import (
    AuthError,
    AuthStore,
    BudgetExceededError,
    ResearchDatabase,
    ResearchError,
    SecurityPolicyError,
)
from .tools import ALLOWED_TOOLS, TOOL_SCHEMAS
from .ui import render_dashboard_html
from .verifier import export_hypotheses_for_trading_agent


class BudgetRequest(BaseModel):
    max_steps: int = Field(default=10, ge=1, le=50)
    max_tool_calls: int = Field(default=6, ge=1, le=50)
    max_wall_seconds: float = Field(default=30.0, gt=0.1, le=600.0)
    max_sources: int = Field(default=12, ge=1, le=100)
    require_review: bool = False
    max_tokens: int = Field(default=100_000, ge=100, le=10_000_000)
    max_cost_usd: float = Field(default=1.0, gt=0.0, le=1000.0)
    max_retries: int = Field(default=2, ge=0, le=10)


class SubmitJobRequest(BaseModel):
    question: str = Field(..., min_length=10, max_length=500)
    domain: str = "quant_finance"
    workflow_profile: str = "standard"
    source_paths: list[str] = Field(default_factory=list)
    inline_sources: list[dict[str, Any]] = Field(default_factory=list)
    custom_hypotheses: list[dict[str, Any]] | None = None
    primary_tool: str = "two_sample_ttest"
    budget: BudgetRequest = Field(default_factory=BudgetRequest)


class RunJobRequest(BaseModel):
    stop_after_step: str | None = None


class RotateTokenRequest(BaseModel):
    role: str = Field(..., min_length=1, max_length=64)


def _build_budget(req_budget: BudgetRequest) -> ResearchBudget:
    supported = {f.name for f in fields(ResearchBudget)}
    raw = req_budget.model_dump()
    return ResearchBudget(**{k: v for k, v in raw.items() if k in supported})


def _table_exists(db: sqlite3.Connection, table_name: str) -> bool:
    row = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _fallback_list_jobs(db_store: ResearchDatabase, limit: int) -> list[dict[str, Any]]:
    with db_store.transaction() as db:
        cols = {row[1] for row in db.execute("PRAGMA table_info(research_jobs)").fetchall()}
        profile_expr = "workflow_profile" if "workflow_profile" in cols else "'standard'"
        rows = db.execute(
            f"SELECT job_id, question, domain, status, require_review, review_approved, "
            f"cancel_requested, created_by, created_at, updated_at, "
            f"{profile_expr} AS workflow_profile "
            "FROM research_jobs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {
            "job_id": r["job_id"],
            "question": r["question"],
            "domain": r["domain"],
            "status": r["status"],
            "require_review": bool(r["require_review"]),
            "review_approved": bool(r["review_approved"]),
            "cancel_requested": bool(r["cancel_requested"]),
            "created_by": r["created_by"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "workflow_profile": r["workflow_profile"],
        }
        for r in rows
    ]


def _fallback_job_details(db_store: ResearchDatabase, job_id: str) -> dict[str, Any]:
    with db_store.transaction() as db:
        job = db.execute("SELECT * FROM research_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not job:
            raise ResearchError(f"Job {job_id} not found")
        rep = db.execute("SELECT report_json FROM reports WHERE job_id = ?", (job_id,)).fetchone()
        sources = [
            {
                "source_id": r["source_id"],
                "title": r["title"],
                "origin": r["origin"],
                "sha256": r["sha256"],
                "stance": r["stance"],
                "injection_blocked": bool(r["injection_blocked"]),
                "acquired_at": r["acquired_at"],
            }
            for r in db.execute(
                "SELECT source_id, title, origin, sha256, stance, injection_blocked, acquired_at "
                "FROM sources WHERE job_id = ?",
                (job_id,),
            ).fetchall()
        ]
        hyps = [
            dict(r)
            for r in db.execute("SELECT * FROM hypotheses WHERE job_id = ?", (job_id,)).fetchall()
        ]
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
    job_dict = dict(job)
    return {
        "job_id": job_id,
        "question": job_dict["question"],
        "domain": job_dict["domain"],
        "workflow_profile": job_dict.get("workflow_profile", "standard"),
        "status": job_dict["status"],
        "require_review": bool(job_dict["require_review"]),
        "review_approved": bool(job_dict["review_approved"]),
        "cancel_requested": bool(job_dict["cancel_requested"]),
        "plan": json.loads(job_dict["plan_json"]),
        "budget": json.loads(job_dict["budget_json"]),
        "budget_usage": json.loads(job_dict.get("budget_usage_json") or "{}"),
        "sources": sources,
        "hypotheses": hyps,
        "checkpoints": checkpoints,
        "report": json.loads(rep["report_json"]) if rep else None,
        "created_at": job_dict["created_at"],
        "updated_at": job_dict["updated_at"],
    }


def _fallback_job_telemetry(db_store: ResearchDatabase, job_id: str) -> dict[str, Any]:
    with db_store.transaction() as db:
        job = db.execute("SELECT * FROM research_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not job:
            raise ResearchError(f"Job {job_id} not found")
        steps: list[dict[str, Any]] = []
        if _table_exists(db, "step_telemetry"):
            rows = db.execute(
                "SELECT step_id, duration_ms, tokens_in, tokens_out, cost_usd, "
                "retries, status, error_code, created_at "
                "FROM step_telemetry WHERE job_id = ? ORDER BY telemetry_id ASC",
                (job_id,),
            ).fetchall()
            steps = [dict(r) for r in rows]
        tool_rows = [
            {
                "exec_id": r["exec_id"],
                "step_id": r["step_id"],
                "tool_name": r["tool_name"],
                "duration_ms": r["duration_ms"],
                "status": r["status"],
                "created_at": r["created_at"],
            }
            for r in db.execute(
                "SELECT exec_id, step_id, tool_name, duration_ms, status, created_at "
                "FROM tool_executions WHERE job_id = ? ORDER BY created_at ASC",
                (job_id,),
            ).fetchall()
        ]
    job_dict = dict(job)
    return {
        "job_id": job_id,
        "status": job_dict["status"],
        "steps": steps,
        "tool_executions": tool_rows,
        "budget_usage": json.loads(job_dict.get("budget_usage_json") or "{}"),
        "totals": {
            "total_duration_ms": round(sum(float(s.get("duration_ms", 0.0)) for s in steps), 3),
            "tokens_in": sum(int(s.get("tokens_in", 0)) for s in steps),
            "tokens_out": sum(int(s.get("tokens_out", 0)) for s in steps),
            "cost_usd": round(sum(float(s.get("cost_usd", 0.0)) for s in steps), 6),
            "retries": sum(int(s.get("retries", 0)) for s in steps),
            "tool_calls": len(tool_rows),
        },
    }


def _fallback_job_events(db_store: ResearchDatabase, job_id: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with db_store.transaction() as db:
        job = db.execute(
            "SELECT job_id, status, updated_at FROM research_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        if not job:
            raise ResearchError(f"Job {job_id} not found")
        for r in db.execute(
            "SELECT step_id, step_index, status, created_at FROM job_checkpoints "
            "WHERE job_id = ? ORDER BY step_index ASC",
            (job_id,),
        ).fetchall():
            events.append(
                {
                    "type": "checkpoint",
                    "job_id": job_id,
                    "step_id": r["step_id"],
                    "step_index": r["step_index"],
                    "status": r["status"],
                    "ts": r["created_at"],
                }
            )
        if _table_exists(db, "step_telemetry"):
            for r in db.execute(
                "SELECT step_id, duration_ms, tokens_in, tokens_out, cost_usd, "
                "retries, status, created_at FROM step_telemetry "
                "WHERE job_id = ? ORDER BY telemetry_id ASC",
                (job_id,),
            ).fetchall():
                events.append(
                    {
                        "type": "telemetry",
                        "job_id": job_id,
                        "step_id": r["step_id"],
                        "duration_ms": r["duration_ms"],
                        "tokens_in": r["tokens_in"],
                        "tokens_out": r["tokens_out"],
                        "cost_usd": r["cost_usd"],
                        "retries": r["retries"],
                        "status": r["status"],
                        "ts": r["created_at"],
                    }
                )
        for r in db.execute(
            "SELECT seq, ts, actor, action, payload_json FROM audit_log "
            "WHERE payload_json LIKE ? ORDER BY seq ASC",
            (f"%{job_id}%",),
        ).fetchall():
            events.append(
                {
                    "type": "audit",
                    "job_id": job_id,
                    "seq": r["seq"],
                    "actor": r["actor"],
                    "action": r["action"],
                    "payload": json.loads(r["payload_json"]),
                    "ts": r["ts"],
                }
            )
    return events


def _fallback_export_bundle(db_store: ResearchDatabase, job_id: str) -> dict[str, Any]:
    with db_store.transaction() as db:
        job = db.execute("SELECT * FROM research_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if not job:
            raise ResearchError(f"Unknown job_id: {job_id}")
        rep = db.execute(
            "SELECT report_json, verification_json, created_at FROM reports WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        if not rep:
            raise ResearchError(f"No verified report found for job {job_id}")
        verification = json.loads(rep["verification_json"])
        if not verification.get("passed"):
            raise ResearchError(f"Cannot export unverified research report for job {job_id}")
        report = json.loads(rep["report_json"])
    return {
        "bundle_version": "1.0.0",
        "job_id": job_id,
        "question": job["question"],
        "domain": job["domain"],
        "status": job["status"],
        "report": report,
        "verification": verification,
        "created_at": rep["created_at"],
    }


def create_app(
    root_dir: str | Path | None = None, workspace_dir: str | Path | None = None
) -> FastAPI:
    root = Path(root_dir or os.environ.get("RESEARCH_ROOT", ".local/research_data"))
    workspace = Path(workspace_dir or os.environ.get("RESEARCH_WORKSPACE", ".local/corpus"))
    db_store = ResearchDatabase(root)
    auth_store = AuthStore(root)
    auth_store.initialize()
    orchestrator = ResearchOrchestrator(db_store, workspace_root=workspace)

    app = FastAPI(title="Autonomous Research AI System", version="1.0.0")

    def require_auth(authorization: str | None, roles: set[str]) -> dict[str, str]:
        try:
            return auth_store.authenticate(authorization, allowed_roles=roles)
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    @app.get("/", response_class=HTMLResponse)
    @app.get("/ui", response_class=HTMLResponse)
    def workbench_ui() -> HTMLResponse:
        return HTMLResponse(content=render_dashboard_html())

    @app.get("/health")
    def health() -> dict[str, Any]:
        ok, count = db_store.verify_audit_chain()
        return {"status": "ok" if ok else "degraded", "audit_entries": count}

    @app.get("/tools")
    def list_tools(
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        require_auth(authorization, {"admin", "reviewer", "researcher", "viewer"})
        return {"tools": sorted(ALLOWED_TOOLS), "schemas": TOOL_SCHEMAS}

    @app.get("/metrics")
    def metrics(
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        require_auth(authorization, {"admin", "reviewer", "researcher", "viewer"})
        audit_ok, audit_count = db_store.verify_audit_chain()
        with db_store.transaction() as db:
            status_rows = db.execute(
                "SELECT status, COUNT(*) AS cnt FROM research_jobs GROUP BY status"
            ).fetchall()
            counts = {r["status"]: int(r["cnt"]) for r in status_rows}
            tool_row = db.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(AVG(duration_ms), 0.0) AS avg_ms "
                "FROM tool_executions"
            ).fetchone()
            total_tokens = 0
            total_cost = 0.0
            avg_step_ms = float(tool_row["avg_ms"]) if tool_row else 0.0
            if _table_exists(db, "step_telemetry"):
                tel_row = db.execute(
                    "SELECT COALESCE(SUM(tokens_in + tokens_out), 0) AS toks, "
                    "COALESCE(SUM(cost_usd), 0.0) AS cost, "
                    "AVG(duration_ms) AS avg_ms FROM step_telemetry"
                ).fetchone()
                if tel_row:
                    total_tokens = int(tel_row["toks"])
                    total_cost = round(float(tel_row["cost"]), 6)
                    if tel_row["avg_ms"] is not None:
                        avg_step_ms = float(tel_row["avg_ms"])
        return {
            "total_jobs": sum(counts.values()),
            "completed": counts.get("completed", 0),
            "failed": counts.get("verification_failed", 0) + counts.get("failed", 0),
            "awaiting_review": counts.get("awaiting_review", 0),
            "running": counts.get("running", 0),
            "submitted": counts.get("submitted", 0),
            "cancelled": counts.get("cancelled", 0),
            "audit_entries": audit_count,
            "audit_verified": audit_ok,
            "total_tool_executions": int(tool_row["cnt"]) if tool_row else 0,
            "avg_duration_ms": round(avg_step_ms, 3),
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
        }

    @app.get("/jobs")
    def list_jobs(
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        require_auth(authorization, {"admin", "reviewer", "researcher", "viewer"})
        if hasattr(orchestrator, "list_jobs"):
            jobs = orchestrator.list_jobs(limit=limit)
        else:
            jobs = _fallback_list_jobs(db_store, limit=limit)
        return {"jobs": jobs}

    @app.post("/jobs")
    def submit_job(
        req: SubmitJobRequest,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        identity = require_auth(authorization, {"admin", "researcher"})
        try:
            submit_kwargs: dict[str, Any] = {
                "question": req.question,
                "domain": req.domain,
                "source_paths": req.source_paths,
                "inline_sources": req.inline_sources,
                "custom_hypotheses": req.custom_hypotheses,
                "primary_tool": req.primary_tool,
                "budget": _build_budget(req.budget),
                "actor": identity["user"],
            }
            if "workflow_profile" in inspect.signature(orchestrator.submit_job).parameters:
                submit_kwargs["workflow_profile"] = req.workflow_profile
            job = orchestrator.submit_job(**submit_kwargs)
            return {"job_id": job.job_id, "status": job.status, "plan": job.plan.to_dict()}
        except (SecurityPolicyError, BudgetExceededError, ResearchError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/jobs/{job_id}/run")
    def run_job(
        job_id: str,
        req: RunJobRequest | None = None,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        identity = require_auth(authorization, {"admin", "researcher"})
        try:
            return orchestrator.run_job(
                job_id=job_id,
                actor=identity["user"],
                stop_after_step=req.stop_after_step if req else None,
            )
        except (BudgetExceededError, SecurityPolicyError, ResearchError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/jobs/{job_id}/approve")
    def approve_job(
        job_id: str,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        identity = require_auth(authorization, {"admin", "reviewer"})
        try:
            return orchestrator.approve_checkpoint(job_id=job_id, actor=identity["user"])
        except ResearchError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(
        job_id: str,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        identity = require_auth(authorization, {"admin", "researcher"})
        try:
            return orchestrator.request_cancel(job_id=job_id, actor=identity["user"])
        except ResearchError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/jobs/{job_id}")
    def get_job(
        job_id: str,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        require_auth(authorization, {"admin", "reviewer", "researcher", "viewer"})
        if hasattr(orchestrator, "get_job_details"):
            try:
                details = dict(orchestrator.get_job_details(job_id))
                details.setdefault("job_id", job_id)
                return details
            except ResearchError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        try:
            return _fallback_job_details(db_store, job_id)
        except ResearchError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/jobs/{job_id}/telemetry")
    def get_job_telemetry(
        job_id: str,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        require_auth(authorization, {"admin", "reviewer", "researcher", "viewer"})
        if hasattr(orchestrator, "get_job_telemetry"):
            try:
                return orchestrator.get_job_telemetry(job_id)
            except ResearchError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        try:
            return _fallback_job_telemetry(db_store, job_id)
        except ResearchError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/jobs/{job_id}/events")
    def stream_job_events(
        job_id: str,
        once: bool = True,
        authorization: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        require_auth(authorization, {"admin", "reviewer", "researcher", "viewer"})
        with db_store.transaction() as db:
            job_row = db.execute(
                "SELECT status FROM research_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if not job_row:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        job_status = str(job_row["status"])

        if hasattr(orchestrator, "get_job_events"):
            try:
                events = list(orchestrator.get_job_events(job_id))
            except ResearchError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        else:
            events = _fallback_job_events(db_store, job_id)

        def _event_generator() -> Iterator[str]:
            for idx, ev in enumerate(events, start=1):
                ev_type = str(ev.get("type") or ev.get("event") or "message")
                yield f"id: {idx}\nevent: {ev_type}\ndata: {json.dumps(ev)}\n\n"
            end_payload = {"job_id": job_id, "status": job_status, "once": once}
            yield f"event: end\ndata: {json.dumps(end_payload)}\n\n"

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/jobs/{job_id}/export-trading")
    def export_trading(
        job_id: str,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        require_auth(authorization, {"admin", "reviewer", "researcher"})
        try:
            return {"hypotheses": export_hypotheses_for_trading_agent(db_store, job_id)}
        except ResearchError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/jobs/{job_id}/export-bundle")
    def export_bundle(
        job_id: str,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        require_auth(authorization, {"admin", "reviewer", "researcher"})
        exporter = getattr(_verifier_mod, "export_research_bundle", None)
        try:
            if callable(exporter):
                return exporter(db_store, job_id)
            return _fallback_export_bundle(db_store, job_id)
        except ResearchError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/audit/verify")
    def audit_verify(
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        require_auth(authorization, {"admin", "reviewer"})
        ok, count = db_store.verify_audit_chain()
        return {"verified": ok, "entries": count}

    @app.post("/auth/rotate")
    def rotate_token(
        req: RotateTokenRequest,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        identity = require_auth(authorization, {"admin"})
        try:
            new_token = auth_store.rotate_token(req.role)
        except AuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with db_store.transaction() as db:
            db_store.append_audit(
                db,
                identity["user"],
                "token_rotated",
                {"role": req.role},
            )
        return {"role": req.role, "token": new_token}

    return app


app = create_app()
