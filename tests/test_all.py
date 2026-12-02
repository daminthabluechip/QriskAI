import numpy as np
import pytest
from quantumrisk.config import SCENARIOS, BASE
from quantumrisk.contracts import country_loss, metric_values
from quantumrisk.exact import exact_metrics, loss_pmf
from quantumrisk.model import pmfs, sample_states, sample_uniform
from quantumrisk.contracts import losses_from_states
from quantumrisk.estimators import estimate_all, method_names
from quantumrisk import lowrank


def L(levels, rain):
    return int(country_loss(np.array([levels]), np.array([rain]))[0])


def test_steps_and_cap_and_rain():
    assert L([1, 0, 0], 0) == 14          # 10% of 70M = 7M = 14 units
    assert L([2, 0, 0], 0) == 35
    assert L([3, 0, 0], 0) == 70
    assert L([4, 0, 0], 0) == 140
    assert L([4, 4, 4], 0) == 140         # cap at 70M over the term
    assert L([3, 3, 3], 0) == 140         # cap applies to the sum
    assert L([0, 0, 0], 1) == 20          # rain pays once (10M)
    assert L([4, 4, 4], 1) == 160         # max loss 80M


def test_pmfs_valid():
    for p in SCENARIOS.values():
        for pm in pmfs(p):
            assert abs(pm.sum() - 1) < 1e-12 and (pm >= 0).all()
        assert abs(loss_pmf(p).sum() - 1) < 1e-12


def test_exact_vs_bruteforce_mc():
    p = BASE
    ex = exact_metrics(p)
    rng = np.random.default_rng(1)
    n_tot, chunk = 5_000_000, 1_000_000
    acc = {k: [] for k in ("expected_loss", "joint_attachment", "exceedance")}
    for _ in range(n_tot // chunk):
        st = sample_states(pmfs(p), sample_uniform(chunk, rng))
        v = metric_values(*losses_from_states(st), p.threshold_m)
        for k in acc:
            acc[k].append(v[k])
    for k, parts in acc.items():
        x = np.concatenate(parts)
        se = x.std(ddof=1) / np.sqrt(len(x))
        assert abs(x.mean() - ex[k]) < 3 * se, k


def test_independent_scenario_has_product_structure():
    P = loss_pmf(SCENARIOS["independent"])
    assert np.allclose(P, np.outer(P.sum(1), P.sum(0)), atol=1e-12)


def test_estimators_within_ci_easy_metrics():
    p = BASE
    ex = exact_metrics(p)
    for meth in ("mc", "importance", "qi_rank2"):
        r = estimate_all(meth, p, 100_000, 7)
        for m in ("expected_loss", "joint_attachment"):
            assert abs(r[m]["estimate"] - ex[m]) < 4 * r[m]["se"], (meth, m)


def test_importance_beats_mc_on_rarest_metric():
    p = BASE
    ex = exact_metrics(p)["both_exhausted"]
    err = {}
    for meth in ("mc", "importance"):
        e = np.array([estimate_all(meth, p, 20_000, s)["both_exhausted"]["estimate"] for s in range(40)])
        err[meth] = np.sqrt(np.mean((e - ex) ** 2))
    assert err["importance"] < err["mc"]


@pytest.mark.parametrize("meth", ["importance", "qi_rank2", "qi_rank1"])
def test_unbiased_over_200_runs(meth):
    p = BASE
    ex = exact_metrics(p)["exceedance"]
    e = np.array([estimate_all(meth, p, 5_000, s)["exceedance"]["estimate"] for s in range(200)])
    se = e.std(ddof=1) / np.sqrt(len(e))
    assert abs(e.mean() - ex) < 4 * se


def test_lowrank_ablation_table():
    rows = lowrank.approximation_report(BASE)
    assert len(rows) == 4
    assert rows[-1]["relative_error_frobenius"] < 1e-9     # full rank reproduces J exactly
    assert rows[0]["relative_error_frobenius"] > rows[-1]["relative_error_frobenius"]
