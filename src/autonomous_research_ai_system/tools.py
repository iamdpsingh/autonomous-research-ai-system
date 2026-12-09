"""Multi-domain statistical tools and AST-validated subprocess Python sandbox."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from typing import Any

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge

from .security import ResearchError, SecurityPolicyError

ALLOWED_TOOLS = frozenset(
    {
        # Core existing tools (100% backwards compatible)
        "descriptive_stats",
        "two_sample_ttest",
        "ols_regression",
        "rolling_sharpe_backtest",
        "correlation_matrix",
        # Quant Finance
        "walk_forward_backtest",
        "bootstrap_ci",
        "multiple_testing_correction",
        # Scientific / Meta-Analysis
        "mann_whitney_u",
        "anova_oneway",
        "meta_analysis_pool",
        # Software Engineering
        "latency_percentile_eval",
        # Cybersecurity
        "anomaly_zscore_scan",
        # AST-validated Python Sandbox
        "sandbox_python_exec",
    }
)

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "descriptive_stats": {
        "domain": "general",
        "description": "One-sample descriptive statistics and t-test against zero.",
        "required_fields": ["values"],
        "optional_fields": [],
        "output_fields": [
            "tool",
            "n_samples",
            "effect_size",
            "std",
            "p_value",
            "ci_low",
            "ci_high",
        ],
    },
    "two_sample_ttest": {
        "domain": "general",
        "description": "Welch two-sample t-test comparing treatment vs control.",
        "required_fields": ["treatment", "control"],
        "optional_fields": [],
        "output_fields": [
            "tool",
            "n_samples",
            "effect_size",
            "t_stat",
            "p_value",
            "ci_low",
            "ci_high",
        ],
    },
    "ols_regression": {
        "domain": "general",
        "description": "Ridge-stabilized linear regression with slope, R2, and Pearson p-value.",
        "required_fields": ["x", "y"],
        "optional_fields": [],
        "output_fields": ["tool", "n_samples", "effect_size", "r2", "p_value", "ci_low", "ci_high"],
    },
    "rolling_sharpe_backtest": {
        "domain": "quant_finance",
        "description": "Annualized Sharpe ratio backtest over return series.",
        "required_fields": ["returns"],
        "optional_fields": [],
        "output_fields": ["tool", "n_samples", "effect_size", "p_value", "ci_low", "ci_high"],
    },
    "correlation_matrix": {
        "domain": "general",
        "description": "Correlation matrix and lead-pair Pearson significance test.",
        "required_fields": ["matrix"],
        "optional_fields": [],
        "output_fields": [
            "tool",
            "n_samples",
            "effect_size",
            "p_value",
            "ci_low",
            "ci_high",
            "corr_shape",
        ],
    },
    "walk_forward_backtest": {
        "domain": "quant_finance",
        "description": (
            "In-sample/out-of-sample backtest with Sharpe, Sortino, drawdown, Calmar, and decay."
        ),
        "required_fields": ["returns"],
        "optional_fields": ["is_ratio", "periods_per_year"],
        "output_fields": [
            "tool",
            "n_samples",
            "effect_size",
            "p_value",
            "ci_low",
            "ci_high",
            "is_sharpe",
            "oos_sharpe",
            "oos_sortino",
            "max_drawdown",
            "calmar_ratio",
            "is_to_oos_decay",
        ],
    },
    "bootstrap_ci": {
        "domain": "quant_finance",
        "description": "Seeded non-parametric bootstrap CI and permutation p-value.",
        "required_fields": ["values or (treatment, control)"],
        "optional_fields": ["seed", "n_boot"],
        "output_fields": ["tool", "n_samples", "effect_size", "p_value", "ci_low", "ci_high"],
    },
    "multiple_testing_correction": {
        "domain": "quant_finance",
        "description": "Benjamini-Hochberg FDR and Bonferroni p-value adjustment.",
        "required_fields": ["p_values"],
        "optional_fields": ["alpha"],
        "output_fields": [
            "tool",
            "n_samples",
            "effect_size",
            "p_value",
            "ci_low",
            "ci_high",
            "adjusted_p_values",
            "bonferroni_p_values",
            "rejected_nulls",
        ],
    },
    "mann_whitney_u": {
        "domain": "science",
        "description": "Non-parametric Mann-Whitney U test with rank-biserial correlation.",
        "required_fields": ["treatment", "control"],
        "optional_fields": ["seed", "n_boot"],
        "output_fields": [
            "tool",
            "n_samples",
            "effect_size",
            "u_stat",
            "p_value",
            "ci_low",
            "ci_high",
        ],
    },
    "anova_oneway": {
        "domain": "science",
        "description": "One-way ANOVA with eta-squared effect size and bootstrap CI.",
        "required_fields": ["groups"],
        "optional_fields": ["seed", "n_boot"],
        "output_fields": [
            "tool",
            "n_samples",
            "effect_size",
            "f_stat",
            "p_value",
            "ci_low",
            "ci_high",
        ],
    },
    "meta_analysis_pool": {
        "domain": "science",
        "description": "Inverse-variance fixed-effect meta-analysis with Cochran's Q and I^2.",
        "required_fields": ["effects", "std_errors"],
        "optional_fields": [],
        "output_fields": [
            "tool",
            "n_samples",
            "effect_size",
            "p_value",
            "ci_low",
            "ci_high",
            "cochrans_q",
            "i_squared",
        ],
    },
    "latency_percentile_eval": {
        "domain": "software_engineering",
        "description": "Latency percentile profile (p50/p95/p99) and Welch t-test comparison.",
        "required_fields": ["(baseline_ms, candidate_ms) or latencies_ms"],
        "optional_fields": [],
        "output_fields": [
            "tool",
            "n_samples",
            "effect_size",
            "p_value",
            "ci_low",
            "ci_high",
            "p50",
            "p95",
            "p99",
        ],
    },
    "anomaly_zscore_scan": {
        "domain": "cybersecurity",
        "description": (
            "Robust MAD/z-score anomaly detection with Wilson CI and severity weighting."
        ),
        "required_fields": ["observations"],
        "optional_fields": ["severity_weights", "threshold"],
        "output_fields": [
            "tool",
            "n_samples",
            "effect_size",
            "p_value",
            "ci_low",
            "ci_high",
            "anomaly_indices",
        ],
    },
    "sandbox_python_exec": {
        "domain": "general",
        "description": "AST-validated isolated subprocess Python execution with resource limits.",
        "required_fields": ["code"],
        "optional_fields": ["data"],
        "output_fields": ["tool", "n_samples", "effect_size", "p_value", "ci_low", "ci_high"],
    },
}

_SANDBOX_ALLOWED_MODULES = frozenset({"math", "statistics", "numpy"})
_SANDBOX_FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "open",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "system",
        "popen",
        "subprocess",
        "breakpoint",
        "input",
        "dir",
        "memoryview",
    }
)
_SANDBOX_TIMEOUT_SECONDS = 5.0

_SANDBOX_RUNNER = r"""
import contextlib
import io
import json
import math
import resource
import statistics
import sys

for limit_name, soft, hard in (
    ("RLIMIT_CPU", 4, 4),
    ("RLIMIT_AS", 2 * 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024),
):
    limit_const = getattr(resource, limit_name, None)
    if limit_const is not None:
        try:
            resource.setrlimit(limit_const, (soft, hard))
        except (ValueError, OSError):
            pass

payload = json.loads(sys.stdin.read())
code = payload["code"]
data = payload.get("data", {})

ALLOWED_MODS = {"math", "statistics", "numpy"}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are forbidden")
    root = name.split(".")[0]
    if root not in ALLOWED_MODS:
        raise ImportError(f"Module {name!r} is not allowlisted")
    if any(part.startswith("_") for part in name.split(".")):
        raise ImportError(f"Private module access forbidden: {name!r}")
    return __import__(name, globals, locals, fromlist, level)

safe_builtins = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError,
    "__import__": _safe_import,
}

env = {
    "__builtins__": safe_builtins,
    "data": data,
    "math": math,
    "statistics": statistics,
}

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(code, "<sandbox>", "exec"), env, env)

res = env.get("result")
if isinstance(res, dict):
    sys.stdout.write(json.dumps(res))
else:
    captured = buf.getvalue().strip()
    if not captured:
        raise ValueError("Sandbox code must set 'result' dict or print JSON dict to stdout")
    sys.stdout.write(captured.splitlines()[-1])
"""


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def validate_sandbox_ast(code: str) -> None:
    """Validate user Python source via AST allowlists before isolated subprocess execution."""
    if not isinstance(code, str) or not code.strip():
        raise SecurityPolicyError("Sandbox code must be a non-empty string")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ResearchError(f"Invalid Python syntax in sandbox code: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _SANDBOX_ALLOWED_MODULES or any(
                    part.startswith("_") for part in alias.name.split(".")
                ):
                    raise SecurityPolicyError(f"Forbidden import in sandbox code: {alias.name!r}")
                if alias.name == "*":
                    raise SecurityPolicyError("Wildcard imports are forbidden in sandbox code")

        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise SecurityPolicyError("Relative imports are forbidden in sandbox code")
            root = node.module.split(".")[0]
            if root not in _SANDBOX_ALLOWED_MODULES or any(
                part.startswith("_") for part in node.module.split(".")
            ):
                raise SecurityPolicyError(f"Forbidden import-from in sandbox code: {node.module!r}")
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_"):
                    raise SecurityPolicyError(
                        f"Forbidden imported symbol in sandbox code: {alias.name!r}"
                    )

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _SANDBOX_FORBIDDEN_NAMES:
                raise SecurityPolicyError(
                    f"Forbidden attribute access in sandbox code: {node.attr!r}"
                )

        elif isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id in _SANDBOX_FORBIDDEN_NAMES:
                raise SecurityPolicyError(f"Forbidden identifier in sandbox code: {node.id!r}")

        elif isinstance(node, ast.While):
            raise SecurityPolicyError("While loops are forbidden in sandbox code; use bounded for")

        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise SecurityPolicyError("Global/nonlocal statements are forbidden in sandbox code")


def _run_walk_forward_backtest(payload: dict[str, Any]) -> dict[str, Any]:
    rets = np.asarray(payload.get("returns", []), dtype=float)
    is_ratio = float(payload.get("is_ratio", 0.6))
    periods_per_year = int(payload.get("periods_per_year", 252))
    if len(rets) < 10:
        raise ResearchError("walk_forward_backtest requires >= 10 return observations")
    if not (0.1 <= is_ratio <= 0.9):
        raise ResearchError("walk_forward_backtest requires 0.1 <= is_ratio <= 0.9")
    if periods_per_year < 1:
        raise ResearchError("walk_forward_backtest requires periods_per_year >= 1")

    split_idx = max(3, min(len(rets) - 3, int(round(len(rets) * is_ratio))))
    is_rets = rets[:split_idx]
    oos_rets = rets[split_idx:]

    is_std = float(np.std(is_rets, ddof=1)) or 1e-9
    is_sharpe = float(math.sqrt(periods_per_year) * np.mean(is_rets) / is_std)

    oos_mean = float(np.mean(oos_rets))
    oos_std = float(np.std(oos_rets, ddof=1)) or 1e-9
    oos_sharpe = float(math.sqrt(periods_per_year) * oos_mean / oos_std)

    downside = np.minimum(0.0, oos_rets)
    downside_dev = float(np.sqrt(np.mean(downside**2))) or 1e-9
    oos_sortino = float(math.sqrt(periods_per_year) * oos_mean / downside_dev)

    wealth = np.cumprod(1.0 + oos_rets)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
    drawdowns = (wealth - peaks) / np.where(peaks > 0.0, peaks, 1.0)
    max_drawdown = abs(float(np.min(drawdowns)))

    ann_return = oos_mean * periods_per_year
    calmar_ratio = float(ann_return / max(max_drawdown, 1e-9))
    decay = float(is_sharpe - oos_sharpe)

    _, p_raw = stats.ttest_1samp(oos_rets, 0.0)
    p_val = _safe_float(p_raw, 1.0)
    se_sharpe = math.sqrt(
        (1.0 + 0.5 * (oos_sharpe**2) / periods_per_year) / len(oos_rets)
    ) * math.sqrt(periods_per_year)
    ci_low = oos_sharpe - 1.96 * se_sharpe
    ci_high = oos_sharpe + 1.96 * se_sharpe

    return {
        "tool": "walk_forward_backtest",
        "n_samples": int(len(rets)),
        "is_samples": int(len(is_rets)),
        "oos_samples": int(len(oos_rets)),
        "effect_size": round(oos_sharpe, 6),
        "is_sharpe": round(is_sharpe, 6),
        "oos_sharpe": round(oos_sharpe, 6),
        "oos_sortino": round(oos_sortino, 6),
        "max_drawdown": round(max_drawdown, 6),
        "calmar_ratio": round(calmar_ratio, 6),
        "is_to_oos_decay": round(decay, 6),
        "p_value": round(p_val, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
    }


def _run_bootstrap_ci(payload: dict[str, Any]) -> dict[str, Any]:
    seed = payload.get("seed", 42)
    n_boot = payload.get("n_boot", 500)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ResearchError("bootstrap_ci requires an unsigned 64-bit seed")
    if type(n_boot) is not int or not 20 <= n_boot <= 10000:
        raise ResearchError("bootstrap_ci requires 20 to 10000 integer resamples")
    has_two = "treatment" in payload or "control" in payload
    if has_two and "values" in payload:
        raise ResearchError("Ambiguous bootstrap inputs")
    names = ("treatment", "control") if has_two else ("values",)
    samples = []
    for name in names:
        raw = payload.get(name)
        if not isinstance(raw, (list, tuple)) or not 2 <= len(raw) <= 100000:
            raise ResearchError("Expected 2 to 100000 observations per group")
        if any(type(x) not in (int, float) or not -1e100 <= x <= 1e100 for x in raw):
            raise ResearchError("Expected bounded finite numeric observations")
        samples.append(np.asarray(raw, dtype=float))
    if n_boot * sum(map(len, samples)) > 10_000_000:
        raise ResearchError("Bootstrap work budget exceeded")
    rng = np.random.default_rng(seed)

    def batches(size):
        step = max(1, 65536 // size)
        for offset in range(0, n_boot, step):
            yield slice(offset, min(offset + step, n_boot))

    def means(sample):
        result = np.empty(n_boot)
        for part in batches(len(sample)):
            indices = rng.integers(0, len(sample), size=(part.stop - part.start, len(sample)))
            result[part] = np.mean(sample[indices], axis=1)
        return result

    if has_two:
        treat, ctrl = samples
        obs_diff = float(np.mean(treat) - np.mean(ctrl))
        boot_stats = means(treat) - means(ctrl)

        pooled = np.concatenate([treat, ctrl])
        n_t = len(treat)
        extreme = 0
        for _ in range(n_boot):
            perm = rng.permutation(pooled)
            perm_diff = float(np.mean(perm[:n_t]) - np.mean(perm[n_t:]))
            if abs(perm_diff) >= abs(obs_diff) - 1e-12:
                extreme += 1
        p_val = (extreme + 1.0) / (n_boot + 1.0)
        n_samples = int(min(len(treat), len(ctrl)))
        effect = obs_diff
    else:
        vals = samples[0]
        obs_mean = float(np.mean(vals))
        boot_stats = means(vals)
        extreme = 0
        for part in batches(len(vals)):
            signs = rng.choice(np.array([-1.0, 1.0]), size=(part.stop - part.start, len(vals)))
            perm_means = np.mean(vals * signs, axis=1)
            extreme += int(np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-12))
        p_val = (extreme + 1.0) / (n_boot + 1.0)
        n_samples = int(len(vals))
        effect = obs_mean

    ci_low, ci_high = np.percentile(boot_stats, [2.5, 97.5])
    return {
        "tool": "bootstrap_ci",
        "n_samples": n_samples,
        "effect_size": round(effect, 6),
        "p_value": round(float(p_val), 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "n_boot": n_boot,
        "seed": seed,
    }


def _run_multiple_testing_correction(payload: dict[str, Any]) -> dict[str, Any]:
    raw_p = payload.get("p_values", [])
    alpha = float(payload.get("alpha", 0.05))
    p_arr = np.asarray(raw_p, dtype=float)
    m = len(p_arr)
    if m < 1:
        raise ResearchError("multiple_testing_correction requires >= 1 p-value")
    if np.any((p_arr < 0.0) | (p_arr > 1.0) | ~np.isfinite(p_arr)):
        raise ResearchError("All p_values must be finite floats in [0.0, 1.0]")
    if not (0.0 < alpha < 1.0):
        raise ResearchError("alpha must be in (0.0, 1.0)")

    order = np.argsort(p_arr)
    sorted_p = p_arr[order]
    ranks = np.arange(1, m + 1, dtype=float)
    bh_sorted = sorted_p * m / ranks
    bh_sorted = np.minimum.accumulate(bh_sorted[::-1])[::-1]
    bh_sorted = np.clip(bh_sorted, 0.0, 1.0)

    bh_adjusted = np.empty(m, dtype=float)
    bh_adjusted[order] = bh_sorted
    bonf_adjusted = np.clip(p_arr * m, 0.0, 1.0)

    rejected = [bool(p < alpha) for p in bh_adjusted]
    n_rejected = sum(rejected)
    frac_rejected = n_rejected / m
    ci_low, ci_high = _wilson_ci(n_rejected, m)

    return {
        "tool": "multiple_testing_correction",
        "n_samples": int(m),
        "effect_size": round(frac_rejected, 6),
        "p_value": round(float(np.min(bh_adjusted)), 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "adjusted_p_values": [round(float(x), 6) for x in bh_adjusted],
        "bonferroni_p_values": [round(float(x), 6) for x in bonf_adjusted],
        "rejected_nulls": rejected,
        "rejected_count": n_rejected,
        "alpha": alpha,
    }


def _run_mann_whitney_u(payload: dict[str, Any]) -> dict[str, Any]:
    treat = np.asarray(payload.get("treatment", []), dtype=float)
    ctrl = np.asarray(payload.get("control", []), dtype=float)
    if len(treat) < 2 or len(ctrl) < 2:
        raise ResearchError("mann_whitney_u requires >= 2 samples in treatment and control")

    u_stat, p_val = stats.mannwhitneyu(treat, ctrl, alternative="two-sided")
    n1, n2 = len(treat), len(ctrl)
    r_rb = float((2.0 * float(u_stat)) / (n1 * n2) - 1.0)

    seed = int(payload.get("seed", 42))
    n_boot = int(payload.get("n_boot", 300))
    rng = np.random.default_rng(seed)
    boot_r = np.empty(n_boot, dtype=float)
    for b_idx in range(n_boot):
        t_sample = treat[rng.integers(0, n1, size=n1)]
        c_sample = ctrl[rng.integers(0, n2, size=n2)]
        u_b, _ = stats.mannwhitneyu(t_sample, c_sample, alternative="two-sided")
        boot_r[b_idx] = (2.0 * float(u_b)) / (n1 * n2) - 1.0
    ci_low, ci_high = np.percentile(boot_r, [2.5, 97.5])

    return {
        "tool": "mann_whitney_u",
        "n_samples": int(min(n1, n2)),
        "u_stat": round(float(u_stat), 6),
        "effect_size": round(r_rb, 6),
        "p_value": round(_safe_float(p_val, 1.0), 6),
        "ci_low": round(max(-1.0, min(float(ci_low), r_rb)), 6),
        "ci_high": round(min(1.0, max(float(ci_high), r_rb)), 6),
    }


def _run_anova_oneway(payload: dict[str, Any]) -> dict[str, Any]:
    raw_groups = payload.get("groups", [])
    if not isinstance(raw_groups, list) or len(raw_groups) < 2:
        raise ResearchError("anova_oneway requires at least 2 groups")
    groups = [np.asarray(g, dtype=float) for g in raw_groups]
    if any(len(g) < 2 for g in groups):
        raise ResearchError("anova_oneway requires >= 2 samples per group")

    f_stat, p_val = stats.f_oneway(*groups)
    all_vals = np.concatenate(groups)
    grand_mean = float(np.mean(all_vals))
    ss_total = float(np.sum((all_vals - grand_mean) ** 2))
    ss_between = float(sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups))
    eta_sq = float(ss_between / ss_total) if ss_total > 0.0 else 0.0

    seed = int(payload.get("seed", 42))
    n_boot = int(payload.get("n_boot", 300))
    rng = np.random.default_rng(seed)
    boot_eta = np.empty(n_boot, dtype=float)
    for b_idx in range(n_boot):
        b_groups = [g[rng.integers(0, len(g), size=len(g))] for g in groups]
        b_all = np.concatenate(b_groups)
        b_grand = float(np.mean(b_all))
        b_tot = float(np.sum((b_all - b_grand) ** 2))
        b_bet = float(sum(len(bg) * (float(np.mean(bg)) - b_grand) ** 2 for bg in b_groups))
        boot_eta[b_idx] = (b_bet / b_tot) if b_tot > 0.0 else 0.0
    ci_low, ci_high = np.percentile(boot_eta, [2.5, 97.5])

    return {
        "tool": "anova_oneway",
        "n_samples": int(len(all_vals)),
        "n_groups": len(groups),
        "f_stat": round(_safe_float(f_stat, 0.0), 6),
        "effect_size": round(eta_sq, 6),
        "p_value": round(_safe_float(p_val, 1.0), 6),
        "ci_low": round(max(0.0, min(float(ci_low), eta_sq)), 6),
        "ci_high": round(min(1.0, max(float(ci_high), eta_sq)), 6),
    }


def _run_meta_analysis_pool(payload: dict[str, Any]) -> dict[str, Any]:
    effects = np.asarray(payload.get("effects", []), dtype=float)
    std_errors = np.asarray(payload.get("std_errors", []), dtype=float)
    if len(effects) < 2 or len(effects) != len(std_errors):
        raise ResearchError("meta_analysis_pool requires aligned effects and std_errors (>= 2)")
    if np.any(std_errors <= 0.0) or not np.all(np.isfinite(std_errors)):
        raise ResearchError("meta_analysis_pool requires strictly positive finite std_errors")

    weights = 1.0 / (std_errors**2)
    sum_w = float(np.sum(weights))
    pooled = float(np.sum(weights * effects) / sum_w)
    pooled_se = math.sqrt(1.0 / sum_w)
    cochrans_q = float(np.sum(weights * (effects - pooled) ** 2))
    df = len(effects) - 1
    i_squared = max(0.0, (cochrans_q - df) / cochrans_q * 100.0) if cochrans_q > 0.0 else 0.0
    q_p_val = float(stats.chi2.sf(cochrans_q, df))

    z_stat = pooled / pooled_se
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    return {
        "tool": "meta_analysis_pool",
        "n_samples": int(len(effects)),
        "effect_size": round(pooled, 6),
        "pooled_se": round(pooled_se, 6),
        "cochrans_q": round(cochrans_q, 6),
        "i_squared": round(i_squared, 6),
        "q_p_value": round(_safe_float(q_p_val, 1.0), 6),
        "p_value": round(_safe_float(p_val, 1.0), 6),
        "ci_low": round(pooled - 1.96 * pooled_se, 6),
        "ci_high": round(pooled + 1.96 * pooled_se, 6),
    }


def _run_latency_percentile_eval(payload: dict[str, Any]) -> dict[str, Any]:
    if "baseline_ms" in payload and "candidate_ms" in payload:
        base = np.asarray(payload["baseline_ms"], dtype=float)
        cand = np.asarray(payload["candidate_ms"], dtype=float)
        if len(base) < 2 or len(cand) < 2:
            raise ResearchError(
                "latency_percentile_eval requires >= 2 samples in baseline_ms and candidate_ms"
            )
        p50, p95, p99 = (float(x) for x in np.percentile(cand, [50, 95, 99]))
        b_p50, b_p95, b_p99 = (float(x) for x in np.percentile(base, [50, 95, 99]))
        reduction = float(np.mean(base) - np.mean(cand))
        t_stat, p_val = stats.ttest_ind(base, cand, equal_var=False)
        se = float(np.sqrt(np.var(base, ddof=1) / len(base) + np.var(cand, ddof=1) / len(cand)))
        return {
            "tool": "latency_percentile_eval",
            "n_samples": int(min(len(base), len(cand))),
            "effect_size": round(reduction, 6),
            "t_stat": round(_safe_float(t_stat, 0.0), 6),
            "p_value": round(_safe_float(p_val, 1.0), 6),
            "ci_low": round(reduction - 1.96 * se, 6),
            "ci_high": round(reduction + 1.96 * se, 6),
            "p50": round(p50, 6),
            "p95": round(p95, 6),
            "p99": round(p99, 6),
            "baseline_p50": round(b_p50, 6),
            "baseline_p95": round(b_p95, 6),
            "baseline_p99": round(b_p99, 6),
        }

    lat = np.asarray(payload.get("latencies_ms", []), dtype=float)
    if len(lat) < 2:
        raise ResearchError(
            "latency_percentile_eval requires baseline_ms/candidate_ms or >= 2 latencies_ms"
        )
    p50, p95, p99 = (float(x) for x in np.percentile(lat, [50, 95, 99]))
    mean_lat = float(np.mean(lat))
    se = float(np.std(lat, ddof=1) / np.sqrt(len(lat)))
    t_stat, p_val = stats.ttest_1samp(lat, 0.0)
    return {
        "tool": "latency_percentile_eval",
        "n_samples": int(len(lat)),
        "effect_size": round(mean_lat, 6),
        "t_stat": round(_safe_float(t_stat, 0.0), 6),
        "p_value": round(_safe_float(p_val, 1.0), 6),
        "ci_low": round(mean_lat - 1.96 * se, 6),
        "ci_high": round(mean_lat + 1.96 * se, 6),
        "p50": round(p50, 6),
        "p95": round(p95, 6),
        "p99": round(p99, 6),
    }


def _run_anomaly_zscore_scan(payload: dict[str, Any]) -> dict[str, Any]:
    obs = np.asarray(payload.get("observations", []), dtype=float)
    threshold = float(payload.get("threshold", 3.5))
    if len(obs) < 3:
        raise ResearchError("anomaly_zscore_scan requires >= 3 observations")
    if threshold <= 0.0:
        raise ResearchError("anomaly_zscore_scan requires threshold > 0")

    weights_raw = payload.get("severity_weights")
    if weights_raw is not None:
        weights = np.asarray(weights_raw, dtype=float)
        if len(weights) != len(obs) or np.any(weights < 0.0):
            raise ResearchError("severity_weights must align with observations and be non-negative")
    else:
        weights = None

    median = float(np.median(obs))
    mad = float(np.median(np.abs(obs - median)))
    if mad > 0.0:
        z_scores = 0.6745 * (obs - median) / mad
    else:
        std = float(np.std(obs, ddof=1))
        z_scores = (obs - float(np.mean(obs))) / std if std > 0.0 else np.zeros_like(obs)

    anomaly_indices = [int(i) for i, z in enumerate(z_scores) if abs(float(z)) > threshold]
    n_anom = len(anomaly_indices)
    n_total = len(obs)

    if weights is not None and float(np.sum(weights)) > 0.0:
        effect = float(np.sum(weights[anomaly_indices]) / np.sum(weights)) if n_anom else 0.0
    else:
        effect = n_anom / n_total

    expected_tail = max(1e-6, min(0.5, float(2.0 * stats.norm.sf(threshold))))
    p_val = (
        float(stats.binomtest(n_anom, n_total, expected_tail, alternative="greater").pvalue)
        if n_anom > 0
        else 1.0
    )
    ci_low, ci_high = _wilson_ci(n_anom, n_total)
    max_abs_z = float(np.max(np.abs(z_scores))) if len(z_scores) else 0.0

    return {
        "tool": "anomaly_zscore_scan",
        "n_samples": int(n_total),
        "effect_size": round(effect, 6),
        "anomaly_count": n_anom,
        "anomaly_indices": anomaly_indices,
        "max_abs_zscore": round(max_abs_z, 6),
        "p_value": round(_safe_float(p_val, 1.0), 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
    }


def _run_sandbox_python_exec(payload: dict[str, Any]) -> dict[str, Any]:
    code = payload.get("code", "")
    validate_sandbox_ast(code)

    data = (
        payload["data"] if "data" in payload else {k: v for k, v in payload.items() if k != "code"}
    )
    try:
        stdin_json = json.dumps({"code": code, "data": data})
    except TypeError as exc:
        raise ResearchError(f"Sandbox data must be JSON-serializable: {exc}") from exc

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_RUNNER],
            input=stdin_json,
            text=True,
            capture_output=True,
            timeout=_SANDBOX_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ResearchError(
            f"Sandbox Python execution exceeded timeout ({_SANDBOX_TIMEOUT_SECONDS}s)"
        ) from exc

    if proc.returncode != 0:
        err_msg = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise ResearchError(f"Sandbox Python execution failed: {err_msg}")

    stdout = proc.stdout.strip()
    if not stdout:
        raise ResearchError("Sandbox Python execution produced empty stdout")

    try:
        out_obj = json.loads(stdout.splitlines()[-1])
    except json.JSONDecodeError as exc:
        raise ResearchError(f"Sandbox stdout is not valid JSON: {exc}") from exc

    if not isinstance(out_obj, dict):
        raise ResearchError("Sandbox stdout JSON must be an object/dict")

    required_keys = ("effect_size", "p_value", "ci_low", "ci_high", "n_samples")
    for key in required_keys:
        if key not in out_obj:
            raise ResearchError(f"Sandbox output missing required key {key!r}")
        val = out_obj[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ResearchError(f"Sandbox output key {key!r} must be a finite number")

    sanitized: dict[str, Any] = {
        **out_obj,
        "tool": "sandbox_python_exec",
        "n_samples": int(out_obj["n_samples"]),
        "effect_size": round(float(out_obj["effect_size"]), 6),
        "p_value": round(float(out_obj["p_value"]), 6),
        "ci_low": round(float(out_obj["ci_low"]), 6),
        "ci_high": round(float(out_obj["ci_high"]), 6),
    }
    return sanitized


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
            "t_stat": round(_safe_float(t_stat, 0.0), 6),
            "p_value": round(_safe_float(p_val, 1.0), 6),
            "ci_low": round(diff - ci_half, 6),
            "ci_high": round(diff + ci_half, 6),
        }

    if tool_name == "descriptive_stats":
        vals = np.asarray(payload.get("values", []), dtype=float)
        if len(vals) < 2:
            raise ResearchError("descriptive_stats requires >= 2 values")
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        _, p_val = stats.ttest_1samp(vals, 0.0)
        return {
            "tool": tool_name,
            "n_samples": int(len(vals)),
            "effect_size": round(mean, 6),
            "std": round(float(np.std(vals, ddof=1)), 6),
            "p_value": round(_safe_float(p_val, 1.0), 6),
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
            "p_value": round(_safe_float(p_val, 1.0), 6),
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
            "p_value": round(_safe_float(p_val, 1.0), 6),
            "ci_low": round(slope - 0.1 * abs(slope), 6),
            "ci_high": round(slope + 0.1 * abs(slope), 6),
        }

    if tool_name == "correlation_matrix":
        matrix = np.asarray(payload.get("matrix", []), dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] < 3 or matrix.shape[1] < 2:
            raise ResearchError("correlation_matrix requires 2D matrix (>= 3 rows, >= 2 cols)")
        corr = np.corrcoef(matrix, rowvar=False)
        r_val, p_val = stats.pearsonr(matrix[:, 0], matrix[:, 1])
        r_safe = _safe_float(r_val, 0.0)
        return {
            "tool": tool_name,
            "n_samples": int(matrix.shape[0]),
            "effect_size": round(r_safe, 6),
            "p_value": round(_safe_float(p_val, 1.0), 6),
            "ci_low": round(r_safe - 0.1, 6),
            "ci_high": round(r_safe + 0.1, 6),
            "corr_shape": list(corr.shape),
        }

    handlers = {
        "walk_forward_backtest": _run_walk_forward_backtest,
        "bootstrap_ci": _run_bootstrap_ci,
        "multiple_testing_correction": _run_multiple_testing_correction,
        "mann_whitney_u": _run_mann_whitney_u,
        "anova_oneway": _run_anova_oneway,
        "meta_analysis_pool": _run_meta_analysis_pool,
        "latency_percentile_eval": _run_latency_percentile_eval,
        "anomaly_zscore_scan": _run_anomaly_zscore_scan,
        "sandbox_python_exec": _run_sandbox_python_exec,
    }
    return handlers[tool_name](payload)
