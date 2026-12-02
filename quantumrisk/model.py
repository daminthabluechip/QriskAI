"""Event model. A whole 3-year outcome is 4 categorical draws:
   3 yearly (level_A, level_B) pairs from a 25-state joint pmf J, and 1 rain pair (4 states) from R.
Shared shock = diagonal part of J. Everything else (sampling, exact answers) builds on J and R."""
import numpy as np
from .config import YEARS


def level_pmf(p):
    ex = np.array((1.0,) + tuple(p.exceed) + (0.0,))
    return ex[:-1] - ex[1:]                        # P(level = k), k = 0..4


def yearly_joint(p):
    """5x5 joint pmf of (level_A, level_B) for one year, with common shock."""
    m = level_pmf(p)
    q = np.zeros(5)
    q[1:] = m[1:] / m[1:].sum()                    # level of the shared regional quake
    return (1 - p.p_common) * np.outer(m, m) + p.p_common * np.diag(q)


def rain_joint(p):
    """2x2 joint pmf of rain triggers (A, B) with a shared-driver term."""
    m = np.array([1 - p.rain_p, p.rain_p])
    R = (1 - p.rain_common) * np.outer(m, m)
    R[1, 1] += p.rain_common
    return R


def pmfs(p):
    """Flat pmfs for the 4 draws: [year1, year2, year3, rain]."""
    J, R = yearly_joint(p).ravel(), rain_joint(p).ravel()
    return [J] * YEARS + [R]


def sample_states(pmf_list, u):
    """Inverse-CDF sampling. u has shape (n, 4). Returns int array (n, 4) of state indices."""
    out = np.empty(u.shape, dtype=np.int64)
    for d, pm in enumerate(pmf_list):
        cdf = np.cumsum(pm)
        cdf[-1] = 1.0
        out[:, d] = np.searchsorted(cdf, u[:, d], side="right")
    return np.minimum(out, [len(pm) - 1 for pm in pmf_list])


def sample_uniform(n, rng):
    return rng.random((n, YEARS + 1))
