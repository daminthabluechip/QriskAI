# QuantumRisk AI - 2-day demo

A small Streamlit app that estimates rare joint disaster losses for two countries (synthetic data) and
compares Monte Carlo against Sobol, stratified, importance sampling and a **quantum-inspired
(classical simulation)** low-rank method. **No quantum advantage is claimed**; results are measured and reported as they come out.

## Run it
```
python run_demo.py
```
(creates `.venv`, installs `requirements.txt`, opens the app). Tests: `python -m pytest`.
Re-run benchmark: `python -m quantumrisk.benchmark` (full, ~10 min) or `--quick` (~1-2 min, writes `results/benchmark_quick.csv`).
Pre-computed results are shipped in `results/`.

## Tabs
1. **Scenario & Risk** - pick a scenario, edit inputs, see the 5 metrics (estimate, exact value, 95% CI), loss histogram and exceedance curve.
2. **Method Comparison** - error vs sample budget (log-log), table, an automatically computed winner, a live quick run, and the low-rank ablation (rank, parameters, error).
3. **About & Honesty** - assumptions, disclaimer, no-quantum-advantage statement, downloads (CSV/JSON/Markdown report).

## What is simulated / choices made
- All probabilities are synthetic fixtures (`quantumrisk/config.py`); the official ADB reference numbers were not available, so `results/exact_reference.json` holds our own exact values. Swap in official ones when available.
- Shared shock: each year, with prob `p_common` a regional quake hits both countries at the same level. This slightly raises each country's marginal quake probability.
- `rain_cover` is interpreted as a strongly shared rain trigger (`rain_common` = 5%).
- Money is in units of USD 0.5M so exact enumeration is integer-based.
- Stratified = Latin-hypercube style stratification of each event draw. Importance sampling tilts toward severe outcomes (theta=0.7, tuned by hand on `base`) and reweights with exact likelihood ratios. Quantum-inspired = truncated-SVD (two-site matrix-product-state) proposal of the yearly joint pmf, then the same tilt and reweighting.
- Runtime is measured per run for all five metrics together (one set of samples serves all metrics).

## Limitations / skipped (per plan's drop order)
- Portfolio-size scaling (2/4/6 countries) and a PDF report were **not built**. Equal wall-time is approximated by an efficiency score (RMSE^2 x runtime), not a separate fixed-time experiment.
- Peak memory is not recorded. 1M budget uses 10 seeds (others 30).
- Not validated against real data or official benchmarks.

## Next steps toward the full platform
FastAPI service, PostgreSQL storage, real tensor-network library (quimb), roles/audit trail, scenario-size scaling, official ADB fixtures.

## 5-minute demo script
1. (30s) Open Tab 3: "Synthetic data, not forecasts, no quantum advantage claimed."
2. (90s) Tab 1: show `base`; switch to `common_shock` - joint risk jumps while expected loss moves less. Move the common-shock slider.
3. (30s) Show estimate vs exact and CI on "Both bonds exhausted"; switch method from Monte Carlo to Importance sampling and compare CIs.
4. (90s) Tab 2: metric "Both bonds exhausted"; show error vs budget, point to the automatic winner line.
5. (60s) Scroll to the low-rank ablation; say the quantum-inspired variant does not necessarily win - that's the honest finding.
6. (30s) Click "Run live comparison (quick)".
