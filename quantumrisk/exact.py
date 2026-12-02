"""Exact reference answers: capped term-state convolution (no sampling)."""
import json
import os
import numpy as np
from .config import (EQ_STEP_UNITS, EQ_CAP, RAIN_UNITS, MAX_L, UNIT_M, YEARS, SCENARIOS, METRICS)
from .model import yearly_joint, rain_joint


def loss_pmf(p):
    """Exact joint pmf of (L1, L2) on a (161 x 161) grid, in units of USD 0.5M."""
    J = yearly_joint(p)
    n = EQ_CAP + 1
    E = np.zeros((n, n))
    E[0, 0] = 1.0
    ar = np.arange(n)
    for _ in range(YEARS):                         # one convolution per year, with the cap
        new = np.zeros_like(E)
        for ka, sa in enumerate(EQ_STEP_UNITS):
            ia = np.minimum(ar + sa, EQ_CAP)
            for kb, sb in enumerate(EQ_STEP_UNITS):
                if J[ka, kb] == 0:
                    continue
                ib = np.minimum(ar + sb, EQ_CAP)
                np.add.at(new, (ia[:, None], ib[None, :]), E * J[ka, kb])
        E = new
    R = rain_joint(p)
    P = np.zeros((MAX_L + 1, MAX_L + 1))
    for ra in (0, 1):
        for rb in (0, 1):
            P[ra * RAIN_UNITS: ra * RAIN_UNITS + n, rb * RAIN_UNITS: rb * RAIN_UNITS + n] += E * R[ra, rb]
    return P


def exact_metrics(p, threshold_m=None):
    T = p.threshold_m if threshold_m is None else threshold_m
    P = loss_pmf(p)
    g = np.arange(MAX_L + 1)
    tot = (g[:, None] + g[None, :]) * UNIT_M
    return {
        "expected_loss": float((P * tot).sum()),
        "joint_attachment": float(P[1:, 1:].sum()),
        "exceedance": float(P[tot > T].sum()),
        "stop_loss": float((P * np.maximum(tot - T, 0)).sum()),
        "both_exhausted": float(P[MAX_L, MAX_L]),
    }


def portfolio_loss_distribution(p):
    """Exact pmf of total loss L (USD M grid)."""
    P = loss_pmf(p)
    pm = np.zeros(2 * MAX_L + 1)
    for s in range(2 * MAX_L + 1):
        i = np.arange(max(0, s - MAX_L), min(s, MAX_L) + 1)
        pm[s] = P[i, s - i].sum()
    return np.arange(2 * MAX_L + 1) * UNIT_M, pm


def save_reference(path="results/exact_reference.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ref = {name: exact_metrics(p) for name, p in SCENARIOS.items()}
    with open(path, "w") as f:
        json.dump({"note": "Synthetic reference values computed by exact enumeration; "
                           "NOT official ADB numbers.", "values": ref}, f, indent=2)
    return ref


if __name__ == "__main__":
    for k, v in save_reference().items():
        print(k, v)
