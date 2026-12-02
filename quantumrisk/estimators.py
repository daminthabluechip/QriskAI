"""Monte Carlo, scrambled Sobol, stratified, importance sampling and quantum-inspired low-rank IS.
Every method draws n joint outcomes (= n model evaluations) and returns all five metrics."""
import time
import warnings
import numpy as np
from scipy.stats import qmc
from .config import METRICS, YEARS
from .model import pmfs, yearly_joint, rain_joint, sample_states, sample_uniform
from .contracts import losses_from_states, metric_values
from .metrics import summarize
from . import lowrank

THETA = 0.7   # how strongly importance sampling pushes probability toward severe outcomes

_SEV_J = np.add.outer(np.arange(5), np.arange(5)).ravel().astype(float)   # level_A + level_B
_SEV_R = np.add.outer(np.arange(2), np.arange(2)).ravel().astype(float)


def tilt(pm, sev, theta=None):
    q = pm * np.exp((THETA if theta is None else theta) * sev)
    return q / q.sum()


def method_names():
    return ["mc", "sobol", "stratified", "importance", "qi_rank1", "qi_rank2", "qi_rank3", "qi_full"]


def pretty(m):
    return {"mc": "Monte Carlo", "sobol": "Scrambled Sobol", "stratified": "Stratified",
            "importance": "Importance sampling",
            "qi_rank1": "Quantum-inspired (rank 1)", "qi_rank2": "Quantum-inspired (rank 2)",
            "qi_rank3": "Quantum-inspired (rank 3)",
            "qi_full": "Quantum-inspired (full rank)"}[m]


def proposal(method, p):
    """Sampling pmfs q for the 4 draws (true pmfs are model.pmfs(p))."""
    true = pmfs(p)
    if method in ("mc", "sobol", "stratified"):
        return true
    J, R = yearly_joint(p), rain_joint(p)
    if method == "importance":
        return [tilt(true[0], _SEV_J)] * YEARS + [tilt(true[3], _SEV_R)]
    r = {"qi_rank1": 1, "qi_rank2": 2, "qi_rank3": 3, "qi_full": lowrank.FULL_RANK}[method]
    qj = tilt(lowrank.lowrank_pmf(J, r), _SEV_J)
    qr = tilt(lowrank.rain_lowrank(p, r), _SEV_R)
    return [qj] * YEARS + [qr]


def _uniforms(method, n, rng):
    d = YEARS + 1
    if method == "sobol":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return qmc.Sobol(d=d, scramble=True, seed=rng).random(n)
    if method == "stratified":      # Latin-hypercube style: one draw per stratum in every dimension
        u = np.empty((n, d))
        for j in range(d):
            u[:, j] = (rng.permutation(n) + rng.random(n)) / n
        return u
    return sample_uniform(n, rng)


def estimate_all(method, p, n, seed):
    """Returns {metric: dict(estimate, se, ci_low, ci_high, evaluations, runtime)}."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    true, q = pmfs(p), proposal(method, p)
    states = sample_states(q, _uniforms(method, n, rng))
    if method in ("mc", "sobol", "stratified"):
        w = None
    else:                               # exact likelihood ratio -> unbiased
        w = np.ones(n)
        for d in range(YEARS + 1):
            w *= true[d][states[:, d]] / q[d][states[:, d]]
    L1, L2 = losses_from_states(states)
    vals = metric_values(L1, L2, p.threshold_m)
    res = {}
    out = {}
    for m in METRICS:
        est, se, ci = summarize(vals[m], w)
        out[m] = dict(estimate=est, se=se, ci_low=ci[0], ci_high=ci[1], evaluations=n)
    rt = time.perf_counter() - t0
    for m in METRICS:
        out[m]["runtime"] = rt
    return out


def estimate(method, p, metric, n, seed):
    """Single-metric convenience wrapper: (scenario params, metric, n_samples, seed)."""
    return estimate_all(method, p, n, seed)[metric]
