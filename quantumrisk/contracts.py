"""Payout logic: stepped earthquake payouts, 3-year cap, one rain payout per term."""
import numpy as np
from .config import EQ_STEP_UNITS, EQ_CAP, RAIN_UNITS, UNIT_M, YEARS

_STEPS = np.array(EQ_STEP_UNITS)


def country_loss(levels, rain):
    """levels: (n, years) earthquake levels 0..4; rain: (n,) 0/1. Returns loss in units."""
    eq = np.minimum(_STEPS[levels].sum(axis=1), EQ_CAP)
    return eq + RAIN_UNITS * rain


def losses_from_states(states):
    """states: (n, 4) state indices from model.sample_states -> (L1, L2) in units."""
    yr = states[:, :YEARS]
    ka, kb = yr // 5, yr % 5
    r = states[:, YEARS]
    return country_loss(ka, r // 2), country_loss(kb, r % 2)


def metric_values(L1, L2, threshold_m):
    """Per-sample values of the five metric functions (L1, L2 in units)."""
    tot = (L1 + L2) * UNIT_M
    full = EQ_CAP + RAIN_UNITS
    return {
        "expected_loss": tot,
        "joint_attachment": ((L1 > 0) & (L2 > 0)).astype(float),
        "exceedance": (tot > threshold_m).astype(float),
        "stop_loss": np.maximum(tot - threshold_m, 0.0),
        "both_exhausted": ((L1 == full) & (L2 == full)).astype(float),
    }
