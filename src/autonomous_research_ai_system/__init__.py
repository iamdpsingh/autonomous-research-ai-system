"""Autonomous Research AI System (Project 83)."""

from .api import create_app
from .executor import ALLOWED_TOOLS, ResearchBudget, ResearchOrchestrator, ResearchReport
from .planner import HypothesisSpec, PlanStep, ResearchPlan, build_research_plan
from .security import (
    AuthError,
    AuthStore,
    BudgetExceededError,
    ResearchDatabase,
    ResearchError,
    SecurityPolicyError,
    resolve_workspace_path,
    sanitize_source_text,
    validate_remote_url,
    verify_audit_chain,
)
from .verifier import (
    HTTPProvenanceSourceAdapter,
    ResearchVerifier,
    VerificationResult,
    export_hypotheses_for_trading_agent,
)

__all__ = [
    "ALLOWED_TOOLS",
    "AuthError",
    "AuthStore",
    "BudgetExceededError",
    "HTTPProvenanceSourceAdapter",
    "HypothesisSpec",
    "PlanStep",
    "ResearchBudget",
    "ResearchDatabase",
    "ResearchError",
    "ResearchOrchestrator",
    "ResearchPlan",
    "ResearchReport",
    "ResearchVerifier",
    "SecurityPolicyError",
    "VerificationResult",
    "build_research_plan",
    "create_app",
    "export_hypotheses_for_trading_agent",
    "resolve_workspace_path",
    "sanitize_source_text",
    "validate_remote_url",
    "verify_audit_chain",
]
