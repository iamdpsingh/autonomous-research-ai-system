"""CLI entrypoint for the Autonomous Research AI System."""

from __future__ import annotations

import argparse
import inspect
import json
import sqlite3
from contextlib import closing
from dataclasses import fields
from pathlib import Path
from typing import Any

from . import verifier as _verifier_mod
from .api import _fallback_export_bundle, _fallback_job_details, _fallback_list_jobs, create_app
from .executor import ResearchBudget, ResearchOrchestrator
from .security import AuthStore, ResearchDatabase
from .verifier import export_hypotheses_for_trading_agent


def _build_budget_from_args(args: argparse.Namespace) -> ResearchBudget:
    supported = {f.name for f in fields(ResearchBudget)}
    raw: dict[str, Any] = {
        "max_steps": args.max_steps,
        "max_tool_calls": args.max_tool_calls,
        "max_wall_seconds": args.max_wall_seconds,
        "max_sources": args.max_sources,
        "require_review": args.require_review,
        "max_tokens": args.max_tokens,
        "max_cost_usd": args.max_cost_usd,
        "max_retries": args.max_retries,
    }
    return ResearchBudget(**{k: v for k, v in raw.items() if k in supported})


def _submit_with_compat(
    orch: ResearchOrchestrator,
    *,
    question: str,
    domain: str,
    workflow_profile: str,
    primary_tool: str,
    source_paths: list[str],
    inline_sources: list[dict[str, Any]],
    budget: ResearchBudget,
    actor: str,
) -> Any:
    kwargs: dict[str, Any] = {
        "question": question,
        "domain": domain,
        "source_paths": source_paths,
        "inline_sources": inline_sources,
        "primary_tool": primary_tool,
        "budget": budget,
        "actor": actor,
    }
    if "workflow_profile" in inspect.signature(orch.submit_job).parameters:
        kwargs["workflow_profile"] = workflow_profile
    return orch.submit_job(**kwargs)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="research-ai")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize database and RBAC tokens")
    p_init.add_argument("--root", required=True)

    p_run_fix = sub.add_parser("run-fixture", help="Submit and run a fixture research job")
    p_run_fix.add_argument("--root", required=True)
    p_run_fix.add_argument("--workspace", required=True)
    p_run_fix.add_argument("--question", required=True)
    p_run_fix.add_argument("--source", action="append", required=True)
    p_run_fix.add_argument("--domain", default="quant_finance")
    p_run_fix.add_argument("--profile", default="standard")
    p_run_fix.add_argument("--tool", default="two_sample_ttest")

    p_approve = sub.add_parser("approve", help="Approve human review checkpoint for a job")
    p_approve.add_argument("--root", required=True)
    p_approve.add_argument("--workspace", default=".")
    p_approve.add_argument("--job-id", required=True)

    p_bkp = sub.add_parser("backup", help="Create a verified database + key backup")
    p_bkp.add_argument("--root", required=True)
    p_bkp.add_argument("--dest", required=True)

    p_rst = sub.add_parser("restore", help="Restore database from a verified backup")
    p_rst.add_argument("--root", required=True)
    p_rst.add_argument("--backup", required=True)

    p_aud = sub.add_parser("audit-verify", help="Verify HMAC audit chain integrity")
    p_aud.add_argument("--root", required=True)

    p_serve = sub.add_parser("serve", help="Launch FastAPI + Research Workbench UI server")
    p_serve.add_argument("--root", default=".local/research_data")
    p_serve.add_argument("--workspace", default=".local/corpus")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8083)

    p_sub = sub.add_parser("submit", help="Submit a new research job")
    p_sub.add_argument("--root", required=True)
    p_sub.add_argument("--workspace", default=".")
    p_sub.add_argument("--question", required=True)
    p_sub.add_argument("--domain", default="quant_finance")
    p_sub.add_argument("--profile", "--workflow-profile", dest="profile", default="standard")
    p_sub.add_argument("--tool", "--primary-tool", dest="tool", default="two_sample_ttest")
    p_sub.add_argument("--source", action="append", default=[])
    p_sub.add_argument("--inline-source", action="append", default=[])
    p_sub.add_argument("--require-review", action="store_true")
    p_sub.add_argument("--max-steps", type=int, default=10)
    p_sub.add_argument("--max-tool-calls", type=int, default=6)
    p_sub.add_argument("--max-wall-seconds", type=float, default=30.0)
    p_sub.add_argument("--max-sources", type=int, default=12)
    p_sub.add_argument("--max-tokens", type=int, default=100_000)
    p_sub.add_argument("--max-cost-usd", type=float, default=1.0)
    p_sub.add_argument("--max-retries", type=int, default=2)
    p_sub.add_argument("--actor", default="cli_researcher")

    p_run = sub.add_parser("run", help="Run or resume a submitted research job")
    p_run.add_argument("--root", required=True)
    p_run.add_argument("--workspace", default=".")
    p_run.add_argument("--job-id", required=True)
    p_run.add_argument("--stop-after-step", default=None)
    p_run.add_argument("--actor", default="cli_researcher")

    p_status = sub.add_parser("status", help="Inspect job status, plan, report, and telemetry")
    p_status.add_argument("--root", required=True)
    p_status.add_argument("--workspace", default=".")
    p_status.add_argument("--job-id", required=True)

    p_jobs = sub.add_parser("jobs", help="List recent research jobs")
    p_jobs.add_argument("--root", required=True)
    p_jobs.add_argument("--workspace", default=".")
    p_jobs.add_argument("--limit", type=int, default=50)

    p_exp = sub.add_parser("export", help="Export verified research bundle or trading hypotheses")
    p_exp.add_argument("--root", required=True)
    p_exp.add_argument("--job-id", required=True)
    p_exp.add_argument("--format", choices=["bundle", "trading"], default="bundle")
    p_exp.add_argument("--output", default=None)

    p_mig = sub.add_parser("migrate", help="Migrate SQLite research database schema if needed")
    p_mig.add_argument("--root", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    root = Path(args.root)

    if args.cmd == "init":
        ResearchDatabase(root)
        tokens = AuthStore(root).initialize()
        print(json.dumps({"initialized": True, "tokens": tokens}))
        return 0

    if args.cmd == "run-fixture":
        db = ResearchDatabase(root)
        orch = ResearchOrchestrator(db, args.workspace)
        job = _submit_with_compat(
            orch,
            question=args.question,
            domain=args.domain,
            workflow_profile=args.profile,
            primary_tool=args.tool,
            source_paths=args.source,
            inline_sources=[],
            budget=ResearchBudget(),
            actor="cli_researcher",
        )
        rep = orch.run_job(job.job_id, actor="cli_researcher")
        print(json.dumps({"job_id": job.job_id, "status": rep["status"]}))
        return 0

    if args.cmd == "approve":
        db = ResearchDatabase(root)
        orch = ResearchOrchestrator(db, args.workspace)
        print(json.dumps(orch.approve_checkpoint(args.job_id, actor="cli_reviewer")))
        return 0

    if args.cmd == "backup":
        db = ResearchDatabase(root)
        dest = db.backup(args.dest)
        print(json.dumps({"backup_dir": str(dest)}))
        return 0

    if args.cmd == "restore":
        db = ResearchDatabase(root)
        db.restore(args.backup)
        print(json.dumps({"restored": True}))
        return 0

    if args.cmd == "audit-verify":
        db = ResearchDatabase(root)
        ok, count = db.verify_audit_chain()
        print(json.dumps({"verified": ok, "entries": count}))
        return 0 if ok else 1

    if args.cmd == "serve":
        import uvicorn

        app = create_app(root_dir=root, workspace_dir=Path(args.workspace))
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.cmd == "submit":
        db = ResearchDatabase(root)
        orch = ResearchOrchestrator(db, args.workspace)
        inline_sources = [json.loads(raw) for raw in args.inline_source]
        job = _submit_with_compat(
            orch,
            question=args.question,
            domain=args.domain,
            workflow_profile=args.profile,
            primary_tool=args.tool,
            source_paths=args.source,
            inline_sources=inline_sources,
            budget=_build_budget_from_args(args),
            actor=args.actor,
        )
        print(
            json.dumps(
                {
                    "job_id": job.job_id,
                    "status": job.status,
                    "domain": job.domain,
                    "workflow_profile": getattr(job.plan, "workflow_profile", args.profile),
                    "plan": job.plan.to_dict(),
                }
            )
        )
        return 0

    if args.cmd == "run":
        db = ResearchDatabase(root)
        orch = ResearchOrchestrator(db, args.workspace)
        res = orch.run_job(
            job_id=args.job_id,
            actor=args.actor,
            stop_after_step=args.stop_after_step,
        )
        print(json.dumps(res))
        return 0

    if args.cmd == "status":
        db = ResearchDatabase(root)
        orch = ResearchOrchestrator(db, args.workspace)
        if hasattr(orch, "get_job_details"):
            details = dict(orch.get_job_details(args.job_id))
        else:
            details = _fallback_job_details(db, args.job_id)
        if hasattr(orch, "get_job_telemetry"):
            details["telemetry"] = orch.get_job_telemetry(args.job_id)
        print(json.dumps(details))
        return 0

    if args.cmd == "jobs":
        db = ResearchDatabase(root)
        orch = ResearchOrchestrator(db, args.workspace)
        jobs = (
            orch.list_jobs(limit=args.limit)
            if hasattr(orch, "list_jobs")
            else _fallback_list_jobs(db, limit=args.limit)
        )
        print(json.dumps({"jobs": jobs}))
        return 0

    if args.cmd == "export":
        db = ResearchDatabase(root)
        if args.format == "trading":
            payload: dict[str, Any] = {
                "hypotheses": export_hypotheses_for_trading_agent(db, args.job_id)
            }
        else:
            exporter = getattr(_verifier_mod, "export_research_bundle", None)
            payload = (
                exporter(db, args.job_id)
                if callable(exporter)
                else _fallback_export_bundle(db, args.job_id)
            )
        rendered = json.dumps(payload, indent=2)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0

    if args.cmd == "migrate":
        db_file = root / "research.db"
        prev_version: int | None = None
        if db_file.exists():
            with closing(sqlite3.connect(db_file)) as conn:
                prev_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        db = ResearchDatabase(root)
        post_call_migrated = db.migrate_if_needed()
        with closing(sqlite3.connect(db.db_path)) as conn:
            current_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        migrated = bool(
            post_call_migrated or (prev_version is not None and prev_version != current_version)
        )
        print(
            json.dumps(
                {
                    "migrated": migrated,
                    "previous_version": prev_version,
                    "schema_version": current_version,
                }
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
