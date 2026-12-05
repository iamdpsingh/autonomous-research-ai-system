"""Pluggable reasoning provider layer for autonomous research planning and synthesis."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx

from .security import ResearchError

SUPPORTED_TASK_TYPES: frozenset[str] = frozenset(
    {
        "decompose_question",
        "formulate_hypotheses",
        "select_tools",
        "synthesize_findings",
        "refine_hypothesis",
    }
)

SUPPORTED_DOMAINS: frozenset[str] = frozenset(
    {
        "quant_finance",
        "scientific",
        "software_engineering",
        "cybersecurity",
        "general",
    }
)

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "vs",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "yield",
    }
)

_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}
_DEFAULT_PRICING_PER_1M: tuple[float, float] = (0.50, 1.50)

_DOMAIN_DEFAULTS: dict[str, dict[str, Any]] = {
    "quant_finance": {
        "primary_tool": "two_sample_ttest",
        "secondary_tools": [
            "walk_forward_backtest",
            "bootstrap_ci",
            "multiple_testing_correction",
        ],
        "robustness_tool": "walk_forward_backtest",
        "key_variables": [
            "excess_return",
            "out_of_sample_sharpe",
            "max_drawdown",
            "turnover",
        ],
        "confounders": [
            "regime_shift",
            "data_snooping_bias",
            "transaction_costs",
            "survivorship_bias",
        ],
        "null_hypothesis": "Out-of-sample net excess return minus benchmark is <= 0",
        "robustness_null": "Walk-forward OOS Sharpe stability does not exceed random baseline",
    },
    "scientific": {
        "primary_tool": "two_sample_ttest",
        "secondary_tools": [
            "mann_whitney_u",
            "bootstrap_ci",
            "multiple_testing_correction",
        ],
        "robustness_tool": "mann_whitney_u",
        "key_variables": [
            "treatment_effect",
            "control_baseline",
            "variance_heterogeneity",
            "sample_size",
        ],
        "confounders": [
            "selection_bias",
            "unmeasured_covariates",
            "batch_effects",
            "multiple_comparisons",
        ],
        "null_hypothesis": "Mean treatment outcome minus control outcome is <= 0",
        "robustness_null": "Non-parametric rank-biserial treatment shift is <= 0",
    },
    "software_engineering": {
        "primary_tool": "latency_percentile_eval",
        "secondary_tools": [
            "bootstrap_ci",
            "descriptive_stats",
            "multiple_testing_correction",
        ],
        "robustness_tool": "bootstrap_ci",
        "key_variables": [
            "p50_latency_ms",
            "p95_latency_ms",
            "p99_latency_ms",
            "error_rate",
        ],
        "confounders": [
            "cold_start_warmup",
            "noisy_neighbor_cpu_contention",
            "cache_hit_skew",
            "payload_size_drift",
        ],
        "null_hypothesis": (
            "Candidate implementation shows no latency or throughput improvement over baseline"
        ),
        "robustness_null": "Bootstrap 95% CI for mean latency reduction includes 0",
    },
    "cybersecurity": {
        "primary_tool": "anomaly_zscore_scan",
        "secondary_tools": [
            "bootstrap_ci",
            "mann_whitney_u",
            "multiple_testing_correction",
        ],
        "robustness_tool": "mann_whitney_u",
        "key_variables": [
            "anomaly_rate",
            "robust_mad_zscore",
            "false_positive_rate",
            "alert_severity",
        ],
        "confounders": [
            "benign_traffic_spikes",
            "scheduled_maintenance_windows",
            "sensor_clock_skew",
            "label_drift",
        ],
        "null_hypothesis": (
            "Observed telemetry exhibits no statistically significant anomaly elevation "
            "above baseline"
        ),
        "robustness_null": (
            "Distribution of anomaly scores does not shift significantly from baseline"
        ),
    },
    "general": {
        "primary_tool": "two_sample_ttest",
        "secondary_tools": [
            "bootstrap_ci",
            "descriptive_stats",
            "multiple_testing_correction",
        ],
        "robustness_tool": "bootstrap_ci",
        "key_variables": ["effect_size", "p_value", "confidence_interval", "sample_size"],
        "confounders": [
            "sampling_bias",
            "confounding_variables",
            "measurement_noise",
            "multiple_testing",
        ],
        "null_hypothesis": "Mean treatment/intervention effect minus baseline is <= 0",
        "robustness_null": "Non-parametric bootstrap confidence interval for effect includes 0",
    },
}


@dataclass(frozen=True)
class ModelUsage:
    """Token, cost, and latency telemetry for a single model provider invocation."""

    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float
    provider: str
    model: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelResponse:
    """Structured JSON response paired with usage metadata and raw model output."""

    content: dict[str, Any]
    usage: ModelUsage
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": dict(self.content),
            "usage": self.usage.to_dict(),
            "raw_text": self.raw_text,
        }


@runtime_checkable
class ResearchModelProvider(Protocol):
    """Protocol for pluggable structured reasoning providers."""

    provider_name: str
    model_name: str

    def generate_structured(
        self,
        task_type: str,
        system_prompt: str,
        user_prompt: str,
        context: dict[str, Any] | None = None,
    ) -> ModelResponse:
        """Execute a structured reasoning task and return validated JSON content."""


def _normalize_domain(domain: str | None) -> str:
    raw = (domain or "general").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in SUPPORTED_DOMAINS:
        return raw
    if "quant" in raw or "financ" in raw or "trading" in raw:
        return "quant_finance"
    if "scien" in raw or "bio" in raw or "med" in raw or "phys" in raw:
        return "scientific"
    if "soft" in raw or "eng" in raw or "perf" in raw or "system" in raw:
        return "software_engineering"
    if "cyber" in raw or "sec" in raw or "threat" in raw:
        return "cybersecurity"
    return "general"


def _extract_focus_phrase(question: str, max_terms: int = 5) -> str:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]{1,}", question.lower())
    filtered: list[str] = []
    for tok in tokens:
        if tok not in _STOP_WORDS and tok not in filtered:
            filtered.append(tok)
        if len(filtered) >= max_terms:
            break
    if not filtered:
        return question.strip()[:80]
    return " ".join(filtered)


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


class DeterministicResearchProvider:
    """Zero-network, deterministic offline reasoning engine across research domains."""

    provider_name: str = "deterministic"

    def __init__(self, model_name: str = "deterministic-research-v1") -> None:
        self.model_name = model_name

    def generate_structured(
        self,
        task_type: str,
        system_prompt: str,
        user_prompt: str,
        context: dict[str, Any] | None = None,
    ) -> ModelResponse:
        if task_type not in SUPPORTED_TASK_TYPES:
            raise ResearchError(f"Unsupported reasoning task_type: {task_type}")

        started = time.perf_counter()
        ctx = dict(context or {})
        domain = _normalize_domain(str(ctx.get("domain") or "general"))
        question = str(ctx.get("question") or user_prompt or "").strip()

        if task_type == "decompose_question":
            content = self._decompose_question(question, domain)
        elif task_type == "formulate_hypotheses":
            content = self._formulate_hypotheses(question, domain, ctx)
        elif task_type == "select_tools":
            content = self._select_tools(question, domain, ctx)
        elif task_type == "synthesize_findings":
            content = self._synthesize_findings(question, domain, ctx)
        else:
            content = self._refine_hypothesis(question, domain, ctx)

        raw_text = json.dumps(content, sort_keys=True)
        elapsed_ms = round(max(0.0, (time.perf_counter() - started) * 1000.0), 4)
        ctx_json = json.dumps(ctx, sort_keys=True, default=str)
        prompt_text = f"{system_prompt}\n{user_prompt}\n{ctx_json}"
        usage = ModelUsage(
            prompt_tokens=_estimate_tokens(prompt_text),
            completion_tokens=_estimate_tokens(raw_text),
            cost_usd=0.0,
            latency_ms=elapsed_ms,
            provider=self.provider_name,
            model=self.model_name,
        )
        return ModelResponse(content=content, usage=usage, raw_text=raw_text)

    def _decompose_question(self, question: str, domain: str) -> dict[str, Any]:
        profile = _DOMAIN_DEFAULTS[domain]
        focus = _extract_focus_phrase(question)
        if domain == "quant_finance":
            sub_questions = [
                f"What is the net signal effect size and statistical significance for {focus}?",
                f"Does {focus} remain positive out-of-sample under walk-forward risk metrics?",
                (
                    f"Do findings for {focus} survive bootstrap resampling and "
                    "multiple-testing correction?"
                ),
                f"What contradicting market regimes or negative results limit {focus}?",
            ]
        elif domain == "scientific":
            sub_questions = [
                f"What is the primary treatment-versus-control effect magnitude for {focus}?",
                f"Do non-parametric rank tests and bootstrap intervals confirm {focus}?",
                f"Are {focus} outcomes consistent across subgroups or affected by heterogeneity?",
                f"Which contradicting or null studies challenge {focus}?",
            ]
        elif domain == "software_engineering":
            sub_questions = [
                f"Does {focus} improve p50, p95, and p99 latency or error rates versus baseline?",
                (
                    f"Is the measured improvement for {focus} robust under "
                    "bootstrap confidence bounds?"
                ),
                f"Which workload confounders or tail regressions affect {focus}?",
                f"What negative benchmarks or failed conditions contradict {focus}?",
            ]
        elif domain == "cybersecurity":
            sub_questions = [
                f"Does {focus} produce a statistically elevated anomaly rate relative to baseline?",
                (
                    f"Are detected anomalies for {focus} robust to non-parametric "
                    "distributional shifts?"
                ),
                (
                    f"How sensitive are detections for {focus} to benign spikes and "
                    "false-positive rates?"
                ),
                f"What contradicting benign telemetry or failed detections qualify {focus}?",
            ]
        else:
            sub_questions = [
                f"What empirical effect size and confidence interval are observed for {focus}?",
                f"Does {focus} remain significant under non-parametric resampling checks?",
                f"Which confounding factors or sample-size limits constrain {focus}?",
                f"What contradicting sources or negative results challenge {focus}?",
            ]

        return {
            "domain": domain,
            "question": question,
            "focus": focus,
            "sub_questions": sub_questions,
            "key_variables": list(profile["key_variables"]),
            "confounders": list(profile["confounders"]),
        }

    def _formulate_hypotheses(
        self, question: str, domain: str, ctx: dict[str, Any]
    ) -> dict[str, Any]:
        profile = _DOMAIN_DEFAULTS[domain]
        focus = _extract_focus_phrase(question)
        primary_tool = str(ctx.get("primary_tool") or profile["primary_tool"])
        robustness_tool = str(profile["robustness_tool"])
        min_samples = max(5, int(ctx.get("min_samples", 20)))
        threshold = float(ctx.get("threshold", 0.0))

        hypotheses = [
            {
                "hypothesis_id": "H1",
                "statement": (
                    f"Empirical evidence supports a positive primary effect for: {question}"
                ),
                "null_hypothesis": profile["null_hypothesis"],
                "metric": "effect_size",
                "threshold": threshold,
                "min_samples": min_samples,
                "domain": domain,
                "target_tool": primary_tool,
                "correction_group": "primary",
            },
            {
                "hypothesis_id": "H2",
                "statement": (
                    f"Robustness evaluation confirms persistent effect stability for {focus} "
                    f"under {robustness_tool}"
                ),
                "null_hypothesis": profile["robustness_null"],
                "metric": "effect_size",
                "threshold": threshold,
                "min_samples": min_samples,
                "domain": domain,
                "target_tool": robustness_tool,
                "correction_group": "robustness",
            },
        ]
        return {"domain": domain, "hypotheses": hypotheses}

    def _select_tools(self, question: str, domain: str, ctx: dict[str, Any]) -> dict[str, Any]:
        profile = _DOMAIN_DEFAULTS[domain]
        requested_primary = ctx.get("primary_tool")
        dataset_keys = {str(k).lower() for k in ctx.get("dataset_keys", [])}

        if requested_primary:
            primary_tool = str(requested_primary)
        elif {"baseline_ms", "candidate_ms"} <= dataset_keys or "latencies_ms" in dataset_keys:
            primary_tool = "latency_percentile_eval"
        elif "observations" in dataset_keys:
            primary_tool = "anomaly_zscore_scan"
        elif {"effects", "std_errors"} <= dataset_keys:
            primary_tool = "meta_analysis_pool"
        elif "groups" in dataset_keys:
            primary_tool = "anova_oneway"
        elif "returns" in dataset_keys and domain == "quant_finance":
            primary_tool = "walk_forward_backtest"
        elif {"x", "y"} <= dataset_keys:
            primary_tool = "ols_regression"
        else:
            primary_tool = str(profile["primary_tool"])

        secondary = [t for t in profile["secondary_tools"] if t != primary_tool]
        if "bootstrap_ci" not in secondary and primary_tool != "bootstrap_ci":
            secondary.append("bootstrap_ci")

        rationale = (
            f"Selected primary_tool='{primary_tool}' with complementary checks "
            f"{secondary} for domain='{domain}' based on question focus "
            f"'{_extract_focus_phrase(question)}'."
        )
        return {
            "domain": domain,
            "primary_tool": primary_tool,
            "secondary_tools": secondary,
            "rationale": rationale,
        }

    def _synthesize_findings(
        self, question: str, domain: str, ctx: dict[str, Any]
    ) -> dict[str, Any]:
        hypotheses = list(ctx.get("hypotheses", []))
        tool_outputs = list(ctx.get("tool_outputs", []))
        contradictions = list(ctx.get("contradictions", []))
        sources = list(ctx.get("sources", []))

        supported_count = sum(1 for h in hypotheses if h.get("verdict") == "supported")
        falsified_count = sum(1 for h in hypotheses if h.get("verdict") == "falsified")
        inconclusive_count = sum(
            1 for h in hypotheses if h.get("verdict") not in {"supported", "falsified"}
        )

        negative_results: list[str] = []
        for h in hypotheses:
            verdict = h.get("verdict", "inconclusive")
            if verdict in {"falsified", "inconclusive"}:
                negative_results.append(
                    f"Hypothesis {h.get('hypothesis_id', '?')} ended {verdict} "
                    f"(effect_size={h.get('effect_size')}, p_value={h.get('p_value')})."
                )
        for conflict in contradictions:
            negative_results.append(f"Contradicting evidence detected: {conflict}")
        for src in sources:
            if src.get("stance") == "contradicting":
                negative_results.append(
                    f"Source '{src.get('title', src.get('source_id', 'unknown'))}' "
                    "explicitly contradicts the primary claim."
                )

        limitations: list[str] = [
            f"Analysis executed in domain='{domain}' using {len(tool_outputs)} tool run(s) "
            f"across {len(sources)} registered source(s)."
        ]
        if any(int(t.get("n_samples", 0)) < 30 for t in tool_outputs if isinstance(t, dict)):
            limitations.append(
                "One or more experiments relied on small sample sizes (n < 30), "
                "widening uncertainty."
            )
        if contradictions or any(s.get("stance") == "contradicting" for s in sources):
            limitations.append(
                "Conflicting source stances remain unresolved and require "
                "conservative interpretation."
            )
        if falsified_count > 0:
            limitations.append(
                "At least one tested hypothesis failed falsification criteria and is disclosed."
            )

        if supported_count > 0 and falsified_count == 0 and not negative_results:
            summary = (
                f"Evidence supports {supported_count} hypothesis(es) for '{question}' "
                f"with no contradicting results observed across {len(tool_outputs)} tool run(s)."
            )
            uncertainty_assessment = (
                "Moderate-to-low uncertainty within tested sample bounds; out-of-sample "
                "generalization remains subject to declared confounders."
            )
        else:
            summary = (
                f"Mixed or negative empirical outcome for '{question}': "
                f"{supported_count} supported, {falsified_count} falsified, "
                f"{inconclusive_count} inconclusive; {len(negative_results)} negative/conflicting "
                "finding(s) explicitly disclosed."
            )
            uncertainty_assessment = (
                "Elevated uncertainty due to falsified/inconclusive tests or contradicting "
                "evidence; claims must not be over-extrapolated."
            )

        return {
            "domain": domain,
            "summary": summary,
            "supported_count": supported_count,
            "falsified_count": falsified_count,
            "inconclusive_count": inconclusive_count,
            "negative_results": negative_results,
            "limitations": limitations,
            "uncertainty_assessment": uncertainty_assessment,
            "contradictions_disclosed": bool(negative_results),
        }

    def _refine_hypothesis(self, question: str, domain: str, ctx: dict[str, Any]) -> dict[str, Any]:
        prev = dict(ctx.get("previous_hypothesis") or ctx.get("hypothesis") or {})
        prev_id = str(prev.get("hypothesis_id") or "H1")
        prev_min = max(5, int(prev.get("min_samples", 20)))
        prev_tool = str(prev.get("target_tool") or _DOMAIN_DEFAULTS[domain]["primary_tool"])
        tool_out = dict(ctx.get("tool_output") or {})
        failure_reason = str(
            ctx.get("failure_reason")
            or tool_out.get("verdict")
            or "initial hypothesis falsified or underpowered"
        )

        # Pick a complementary non-parametric or OOS verification tool for follow-up.
        if domain == "quant_finance" and prev_tool != "walk_forward_backtest":
            recommended_tool = "walk_forward_backtest"
        elif domain == "software_engineering" and prev_tool != "bootstrap_ci":
            recommended_tool = "bootstrap_ci"
        elif prev_tool == "two_sample_ttest":
            recommended_tool = "mann_whitney_u"
        else:
            recommended_tool = "bootstrap_ci"

        next_min = max(30, prev_min + 10)
        refined_id = f"{prev_id}_R1"
        focus = _extract_focus_phrase(question or str(prev.get("statement") or "target signal"))

        refined_hypothesis = {
            "hypothesis_id": refined_id,
            "statement": (
                f"Refined regime/subgroup evaluation of {focus} demonstrates positive effect "
                f"under {recommended_tool} with minimum sample floor {next_min}"
            ),
            "null_hypothesis": str(
                prev.get("null_hypothesis") or _DOMAIN_DEFAULTS[domain]["null_hypothesis"]
            ),
            "metric": str(prev.get("metric") or "effect_size"),
            "threshold": float(prev.get("threshold", 0.0)),
            "min_samples": next_min,
            "domain": domain,
            "target_tool": recommended_tool,
            "correction_group": "adaptive_refinement",
        }
        rationale = (
            f"Refined {prev_id} after '{failure_reason}' by switching tool from '{prev_tool}' "
            f"to '{recommended_tool}' and raising min_samples from {prev_min} to {next_min}."
        )
        return {
            "domain": domain,
            "parent_hypothesis_id": prev_id,
            "recommended_tool": recommended_tool,
            "refined_hypothesis": refined_hypothesis,
            "rationale": rationale,
        }


class OpenAICompatibleProvider:
    """OpenAI-compatible /chat/completions structured JSON reasoning provider."""

    provider_name: str = "openai"

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        model: str = "gpt-4o-mini",
        timeout_s: float = 20.0,
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
        backoff_base_s: float = 0.1,
        fallback_to_deterministic: bool = False,
        input_cost_per_1m: float | None = None,
        output_cost_per_1m: float | None = None,
    ) -> None:
        parsed = urlparse(base_url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ResearchError(f"Invalid OpenAI-compatible base_url: {base_url!r}")
        if timeout_s <= 0:
            raise ResearchError("timeout_s must be positive")
        if max_retries < 0:
            raise ResearchError("max_retries must be non-negative")

        self.base_url = base_url.strip().rstrip("/")
        self._api_key = (api_key or "").strip()
        self.model = model.strip() or "gpt-4o-mini"
        self.model_name = self.model
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.transport = transport
        self.backoff_base_s = max(0.0, float(backoff_base_s))
        self.fallback_to_deterministic = bool(fallback_to_deterministic)
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m

        if not self._api_key and self.transport is None and "api.openai.com" in self.base_url:
            raise ResearchError("API key is required for OpenAI provider")

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleProvider(base_url={self.base_url!r}, "
            f"model={self.model!r}, api_key='[REDACTED]')"
        )

    def _scrub_secret(self, text: str) -> str:
        if self._api_key:
            return text.replace(self._api_key, "[REDACTED]")
        return text

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        if self.input_cost_per_1m is not None and self.output_cost_per_1m is not None:
            in_rate, out_rate = float(self.input_cost_per_1m), float(self.output_cost_per_1m)
        else:
            in_rate, out_rate = _DEFAULT_PRICING_PER_1M
            for prefix, rates in _MODEL_PRICING_PER_1M.items():
                if self.model.startswith(prefix):
                    in_rate, out_rate = rates
                    break
        cost = (prompt_tokens / 1_000_000.0) * in_rate + (
            completion_tokens / 1_000_000.0
        ) * out_rate
        return round(cost, 8)

    @staticmethod
    def _extract_json_dict(raw_text: str) -> dict[str, Any]:
        cleaned = raw_text.strip()
        if not cleaned:
            raise ResearchError("Model returned empty response content")

        candidates = [cleaned]
        fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
        candidates.extend(fenced)
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidates.append(cleaned[first_brace : last_brace + 1])

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
            raise ResearchError("Model JSON output must decode to a JSON object")

        raise ResearchError("Model response did not contain valid JSON object")

    def generate_structured(
        self,
        task_type: str,
        system_prompt: str,
        user_prompt: str,
        context: dict[str, Any] | None = None,
    ) -> ModelResponse:
        if task_type not in SUPPORTED_TASK_TYPES:
            raise ResearchError(f"Unsupported reasoning task_type: {task_type}")

        endpoint = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        user_content = user_prompt
        if context:
            user_content = (
                f"task_type={task_type}\n"
                f"prompt={user_prompt}\n"
                f"context={json.dumps(context, sort_keys=True, default=str)}"
            )
        else:
            user_content = f"task_type={task_type}\nprompt={user_prompt}"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
        }

        last_error: Exception | None = None
        started = time.perf_counter()

        try:
            with httpx.Client(timeout=self.timeout_s, transport=self.transport) as client:
                for attempt in range(self.max_retries + 1):
                    try:
                        resp = client.post(endpoint, headers=headers, json=payload)
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        last_error = exc
                        if attempt < self.max_retries:
                            if self.backoff_base_s > 0:
                                time.sleep(self.backoff_base_s * (2**attempt))
                            continue
                        raise ResearchError(
                            self._scrub_secret(
                                f"Model request failed after {self.max_retries + 1} attempts: {exc}"
                            )
                        ) from exc

                    if resp.status_code in {429, 500, 502, 503, 504}:
                        last_error = ResearchError(
                            f"Transient model provider HTTP {resp.status_code}"
                        )
                        if attempt < self.max_retries:
                            if self.backoff_base_s > 0:
                                time.sleep(self.backoff_base_s * (2**attempt))
                            continue
                        raise ResearchError(
                            f"Model provider failed after {self.max_retries + 1} attempts "
                            f"with HTTP {resp.status_code}"
                        )

                    if resp.status_code >= 400:
                        raise ResearchError(
                            f"Model provider rejected request with HTTP {resp.status_code}"
                        )

                    try:
                        body = resp.json()
                    except ValueError as exc:
                        raise ResearchError(
                            "Model provider returned non-JSON HTTP payload"
                        ) from exc

                    choices = body.get("choices")
                    if not isinstance(choices, list) or not choices:
                        raise ResearchError("Model provider response missing 'choices'")
                    message = choices[0].get("message") or {}
                    raw_text = str(message.get("content") or "")
                    content = self._extract_json_dict(raw_text)

                    usage_raw = body.get("usage") or {}
                    prompt_tokens = int(
                        usage_raw.get("prompt_tokens")
                        or _estimate_tokens(f"{system_prompt}\n{user_content}")
                    )
                    completion_tokens = int(
                        usage_raw.get("completion_tokens") or _estimate_tokens(raw_text)
                    )
                    elapsed_ms = round(max(0.0, (time.perf_counter() - started) * 1000.0), 4)
                    usage = ModelUsage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cost_usd=self._estimate_cost(prompt_tokens, completion_tokens),
                        latency_ms=elapsed_ms,
                        provider=self.provider_name,
                        model=self.model,
                    )
                    return ModelResponse(content=content, usage=usage, raw_text=raw_text)
        except ResearchError as exc:
            if self.fallback_to_deterministic:
                return DeterministicResearchProvider().generate_structured(
                    task_type=task_type,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    context=context,
                )
            raise ResearchError(self._scrub_secret(str(exc))) from exc

        raise ResearchError(
            self._scrub_secret(f"Model provider failed: {last_error or 'unknown error'}")
        )


def build_model_provider(provider: str | None = None, **kwargs: Any) -> ResearchModelProvider:
    """Build a ResearchModelProvider from explicit arguments or environment variables."""
    selected = (
        (provider or os.environ.get("RESEARCH_LLM_PROVIDER") or "deterministic").strip().lower()
    )

    if selected in {"deterministic", "offline", "local"}:
        model_name = kwargs.pop("model_name", None) or kwargs.pop("model", None)
        if model_name:
            return DeterministicResearchProvider(model_name=str(model_name))
        return DeterministicResearchProvider()

    if selected in {"openai", "openai_compatible"}:
        base_url = (
            kwargs.pop("base_url", None)
            or os.environ.get("RESEARCH_LLM_BASE_URL")
            or "https://api.openai.com/v1"
        )
        api_key = kwargs.pop("api_key", None) or os.environ.get("RESEARCH_LLM_API_KEY") or ""
        model = kwargs.pop("model", None) or os.environ.get("RESEARCH_LLM_MODEL") or "gpt-4o-mini"
        return OpenAICompatibleProvider(
            base_url=str(base_url),
            api_key=str(api_key),
            model=str(model),
            **kwargs,
        )

    raise ResearchError(f"Unsupported model provider: {selected}")
