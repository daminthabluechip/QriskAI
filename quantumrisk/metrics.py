"""Turn weighted samples into an estimate, standard error and 95% confidence interval."""
import numpy as np


def summarize(values, weights=None):
    n = len(values)
    x = values if weights is None else values * weights
    est = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return est, se, (est - 1.96 * se, est + 1.96 * se)
