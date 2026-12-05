"""CLI entrypoint for the Autonomous Research AI System."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .executor import ResearchBudget, ResearchOrchestrator
from .security import AuthStore, ResearchDatabase


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="research-ai")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--root", required=True)

    p_run = sub.add_parser("run-fixture")
    p_run.add_argument("--root", required=True)
    p_run.add_argument("--workspace", required=True)
    p_run.add_argument("--question", required=True)
    p_run.add_argument("--source", action="append", required=True)

    p_approve = sub.add_parser("approve")
    p_approve.add_argument("--root", required=True)
    p_approve.add_argument("--workspace", default=".")
    p_approve.add_argument("--job-id", required=True)

    p_bkp = sub.add_parser("backup")
    p_bkp.add_argument("--root", required=True)
    p_bkp.add_argument("--dest", required=True)

    p_rst = sub.add_parser("restore")
    p_rst.add_argument("--root", required=True)
    p_rst.add_argument("--backup", required=True)

    p_aud = sub.add_parser("audit-verify")
    p_aud.add_argument("--root", required=True)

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
        job = orch.submit_job(
            question=args.question,
            source_paths=args.source,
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

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
