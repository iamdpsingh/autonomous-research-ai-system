"""FastAPI HTTP API with RBAC enforcement for the Autonomous Research AI System."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .executor import ResearchBudget, ResearchOrchestrator
from .security import (
    AuthError,
    AuthStore,
    BudgetExceededError,
    ResearchDatabase,
    ResearchError,
    SecurityPolicyError,
)
from .verifier import export_hypotheses_for_trading_agent


class BudgetRequest(BaseModel):
    max_steps: int = Field(default=10, ge=1, le=50)
    max_tool_calls: int = Field(default=6, ge=1, le=50)
    max_wall_seconds: float = Field(default=30.0, gt=0.1, le=600.0)
    max_sources: int = Field(default=12, ge=1, le=100)
    require_review: bool = False


class SubmitJobRequest(BaseModel):
    question: str = Field(..., min_length=10, max_length=500)
    domain: str = "quant_finance"
    source_paths: list[str] = Field(default_factory=list)
    inline_sources: list[dict[str, Any]] = Field(default_factory=list)
    custom_hypotheses: list[dict[str, Any]] | None = None
    primary_tool: str = "two_sample_ttest"
    budget: BudgetRequest = Field(default_factory=BudgetRequest)


class RunJobRequest(BaseModel):
    stop_after_step: str | None = None


def create_app(
    root_dir: str | Path | None = None, workspace_dir: str | Path | None = None
) -> FastAPI:
    root = Path(root_dir or os.environ.get("RESEARCH_ROOT", ".local/research_data"))
    workspace = Path(workspace_dir or os.environ.get("RESEARCH_WORKSPACE", ".local/corpus"))
    db_store = ResearchDatabase(root)
    auth_store = AuthStore(root)
    auth_store.initialize()
    orchestrator = ResearchOrchestrator(db_store, workspace_root=workspace)

    app = FastAPI(title="Autonomous Research AI System", version="0.2.0")

    def require_auth(authorization: str | None, roles: set[str]) -> dict[str, str]:
        try:
            return auth_store.authenticate(authorization, allowed_roles=roles)
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        ok, count = db_store.verify_audit_chain()
        return {"status": "ok" if ok else "degraded", "audit_entries": count}

    @app.post("/jobs")
    def submit_job(
        req: SubmitJobRequest,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        identity = require_auth(authorization, {"admin", "researcher"})
        try:
            job = orchestrator.submit_job(
                question=req.question,
                domain=req.domain,
                source_paths=req.source_paths,
                inline_sources=req.inline_sources,
                custom_hypotheses=req.custom_hypotheses,
                primary_tool=req.primary_tool,
                budget=ResearchBudget(**req.budget.model_dump()),
                actor=identity["user"],
            )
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
        with db_store.transaction() as db:
            job = db.execute("SELECT * FROM research_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not job:
                raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
            rep = db.execute(
                "SELECT report_json FROM reports WHERE job_id = ?", (job_id,)
            ).fetchone()
        return {
            "job_id": job_id,
            "status": job["status"],
            "review_approved": bool(job["review_approved"]),
            "report": json.loads(rep["report_json"]) if rep else None,
        }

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

    @app.get("/audit/verify")
    def audit_verify(
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        require_auth(authorization, {"admin", "reviewer"})
        ok, count = db_store.verify_audit_chain()
        return {"verified": ok, "entries": count}

    return app


app = create_app()
