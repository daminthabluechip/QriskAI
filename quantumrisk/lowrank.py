"""Quantum-inspired (classical simulation) low-rank proposal.

The yearly joint pmf of (level_A, level_B) is a 5x5 matrix. A truncated SVD of rank r is the
simplest tensor-train / matrix-product-state with two sites. We use it as a proposal for
importance sampling; exact likelihood ratios keep the estimate unbiased.
NO quantum hardware is used and NO quantum speed-up is claimed."""
import numpy as np
from .model import yearly_joint, rain_joint

FULL_RANK = 5


def truncate(M, r):
    U, s, Vt = np.linalg.svd(M)
    r = min(r, len(s))
    return (U[:, :r] * s[:r]) @ Vt[:r]


def lowrank_pmf(M, r, floor=1e-3):
    """Rank-r approximation, clipped to be a valid pmf. A small share of the true pmf is mixed in
    so the proposal has support wherever the true pmf does (needed for unbiasedness)."""
    A = np.clip(truncate(M, r), 0, None)
    A = A / A.sum() if A.sum() > 0 else M
    Q = (1 - floor) * A + floor * M
    return (Q / Q.sum()).ravel()


def approximation_report(p, ranks=(1, 2, 3, FULL_RANK)):
    """Ablation: how well does rank r reproduce the true yearly joint, and at what size?"""
    J = yearly_joint(p)
    rows = []
    for r in ranks:
        A = truncate(J, r)
        Q = lowrank_pmf(J, r).reshape(5, 5)
        rows.append({
            "rank": "full" if r >= FULL_RANK else str(r),
            "parameters": r * (5 + 5 + 1) if r < FULL_RANK else 25,
            "relative_error_frobenius": float(np.linalg.norm(J - A) / np.linalg.norm(J)),
            "total_variation_of_proposal": float(0.5 * np.abs(Q - J).sum()),
            "P(both level 4) true": float(J[4, 4]),
            "P(both level 4) rank-r": float(max(A[4, 4], 0)),
        })
    return rows


def rain_lowrank(p, r):
    return lowrank_pmf(rain_joint(p), min(r, 2))
