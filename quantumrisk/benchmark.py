"""Repeated-run benchmark. Usage: python -m quantumrisk.benchmark [--quick]"""
import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from .config import SCENARIOS, METRICS
from .exact import exact_metrics
from .estimators import estimate_all, method_names
from . import MODEL_VERSION

FULL_BUDGETS = [1_000, 10_000, 100_000, 1_000_000]
QUICK_BUDGETS = [1_000, 10_000, 100_000]


def run(scenarios=None, budgets=None, n_seeds=30, methods=None, params_override=None, progress=None):
    """Returns an aggregated DataFrame (one row per scenario/metric/method/budget)."""
    scenarios = scenarios or list(SCENARIOS)
    budgets = budgets or FULL_BUDGETS
    methods = methods or method_names()
    rows = []
    for sc in scenarios:
        p = params_override or SCENARIOS[sc]
        exact = exact_metrics(p)
        for n in budgets:
            seeds = n_seeds if n < 1_000_000 else min(n_seeds, 10)   # keep 1M budget affordable
            for meth in methods:
                runs = [estimate_all(meth, p, n, 1000 + s) for s in range(seeds)]
                for m in METRICS:
                    est = np.array([r[m]["estimate"] for r in runs])
                    lo = np.array([r[m]["ci_low"] for r in runs])
                    hi = np.array([r[m]["ci_high"] for r in runs])
                    rows.append(dict(
                        scenario=sc, metric=m, method=meth, budget=n, n_seeds=seeds,
                        exact=exact[m], mean_estimate=est.mean(),
                        rmse=float(np.sqrt(np.mean((est - exact[m]) ** 2))),
                        mean_ci_width=float(np.mean(hi - lo)),
                        ci_coverage=float(np.mean((lo <= exact[m]) & (exact[m] <= hi))),
                        runtime_s=float(np.mean([r[m]["runtime"] for r in runs])),
                        evaluations=n))
            if progress:
                progress(f"{sc}  budget={n:,}")
    return pd.DataFrame(rows)


def write_manifest(path, budgets, n_seeds):
    cpu = platform.processor() or platform.machine()
    manifest = dict(
        model_version=MODEL_VERSION, timestamp=datetime.now(timezone.utc).isoformat(),
        seeds=[1000 + s for s in range(n_seeds)], budgets=budgets,
        scenarios={k: v.as_dict() for k, v in SCENARIOS.items()},
        python=sys.version, platform=platform.platform(), cpu=cpu, cpu_count=os.cpu_count(),
        libraries={m: __import__(m).__version__ for m in ("numpy", "scipy", "pandas")},
        data_source="synthetic", note="Peak memory not recorded in this demo.")
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 budgets, 10 seeds (~1-2 min)")
    a = ap.parse_args()
    budgets, seeds = (QUICK_BUDGETS, 10) if a.quick else (FULL_BUDGETS, 30)
    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    df = run(budgets=budgets, n_seeds=seeds, progress=print)
    name = "benchmark_quick.csv" if a.quick else "benchmark.csv"
    df.to_csv(os.path.join("results", name), index=False)
    write_manifest("results/run_manifest.json", budgets, seeds)
    print(f"done in {time.time() - t0:.0f}s -> results/{name}")


if __name__ == "__main__":
    main()
