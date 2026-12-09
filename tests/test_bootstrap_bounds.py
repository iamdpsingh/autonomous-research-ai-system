import numpy as np
import pytest

from autonomous_research_ai_system.tools import ResearchError, run_sandboxed_tool


@pytest.mark.parametrize(
    "change",
    [
        {"n_boot": 20.5},
        {"seed": True},
        {"seed": -1},
        {"n_boot": 10001},
        {"values": [1, float("nan")]},
        {"values": [1, float("inf")]},
        {"values": [1, True]},
        {"values": [[1], [2]]},
        {"treatment": [1, 2]},
        {"values": [1] * 1001, "n_boot": 10000},
    ],
)
def test_bad_bootstrap_rejected_before_sampling(change, monkeypatch):
    monkeypatch.setattr(np.random, "default_rng", lambda *_: pytest.fail("unexpected sampling"))
    with pytest.raises(ResearchError):
        run_sandboxed_tool("bootstrap_ci", {"values": [1, 2], **change})


@pytest.mark.parametrize("two", [False, True])
def test_batched_results_match_full_seeded_reference(two):
    a = np.arange(257, dtype=float) - 123
    b = np.arange(137, dtype=float) - 68
    n = 501
    rng = np.random.default_rng(7)
    means = rng.choice(a, size=(n, len(a))).mean(axis=1)
    if two:
        payload = {"treatment": a.tolist(), "control": b.tolist()}
        means -= rng.choice(b, size=(n, len(b))).mean(axis=1)
        combined = np.concatenate([a, b])
        permutations = [rng.permutation(combined) for _ in range(n)]
        null = np.array([row[: len(a)].mean() - row[len(a) :].mean() for row in permutations])
    else:
        payload = {"values": a.tolist()}
        null = (rng.choice([-1, 1], size=(n, len(a))) * a).mean(axis=1)
    result = run_sandboxed_tool("bootstrap_ci", {**payload, "seed": 7, "n_boot": n})
    assert result["effect_size"] == 5
    assert result["p_value"] == round((1 + int((abs(null) >= 5 - 1e-12).sum())) / (n + 1), 6)
    assert [result["ci_low"], result["ci_high"]] == [
        round(float(x), 6) for x in np.quantile(means, [0.025, 0.975])
    ]
