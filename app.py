"""QuantumRisk AI demo - Streamlit app. Synthetic data only. No quantum advantage is claimed."""
import dataclasses
import json
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantumrisk import MODEL_VERSION
from quantumrisk.config import SCENARIOS, METRICS, METRIC_LABEL, METRIC_CAPTION
from quantumrisk.exact import exact_metrics, portfolio_loss_distribution
from quantumrisk.estimators import estimate_all, method_names, pretty
from quantumrisk import benchmark, lowrank

st.set_page_config(page_title="QuantumRisk AI demo", layout="wide")
st.title("QuantumRisk AI - rare joint disaster loss demo")
st.caption("Synthetic data | research prototype | 'quantum-inspired' = classical simulation, "
           "no quantum hardware, no quantum advantage claimed.")

RESULTS = "results"
tab1, tab2, tab3 = st.tabs(["Scenario & Risk", "Method Comparison", "About & Honesty"])


def footer(scenario, seed, extra=""):
    st.caption(f"Model version {MODEL_VERSION} | scenario: {scenario} | seed: {seed} | "
               f"data source: synthetic | uncertainty: 95% confidence intervals {extra}")


def fmt(x):
    return f"{x:.3e}" if 0 < abs(x) < 1e-3 else f"{x:.5g}"


# ---------------------------------------------------------------- Tab 1
with tab1:
    sc = st.sidebar.selectbox("Scenario", list(SCENARIOS))
    base = SCENARIOS[sc]
    st.sidebar.markdown("**Edit key inputs**")
    pc = st.sidebar.slider("Common-shock probability / year", 0.0, 0.15, float(base.p_common), 0.005)
    rp = st.sidebar.slider("Rain trigger probability", 0.0, 0.4, float(base.rain_p), 0.01)
    T = st.sidebar.number_input("Threshold T (USD M)", 0.0, 160.0, float(base.threshold_m), 5.0)
    n = st.sidebar.select_slider("Sample budget", [1_000, 10_000, 100_000, 1_000_000], value=100_000)
    meth = st.sidebar.selectbox("Estimation method", method_names(), index=3, format_func=pretty)
    seed = st.sidebar.number_input("Seed", 0, 10**6, 42)
    p = dataclasses.replace(base, p_common=pc, rain_p=rp, threshold_m=T)

    ex = exact_metrics(p)
    est = estimate_all(meth, p, int(n), int(seed))
    st.subheader(f"Five risk metrics - {pretty(meth)}, {n:,} samples")
    cols = st.columns(5)
    for c, m in zip(cols, METRICS):
        e = est[m]
        c.metric(METRIC_LABEL[m].split(" (")[0].split(" P(")[0].split(" E[")[0], fmt(e["estimate"]))
        c.caption(f"Exact: {fmt(ex[m])}\n\n95% CI: [{fmt(e['ci_low'])}, {fmt(e['ci_high'])}]\n\n"
                  f"{METRIC_CAPTION[m]}")
        if e["ci_low"] > ex[m] or e["ci_high"] < ex[m]:
            c.caption(":orange[exact value is outside this CI (happens ~5% of the time)]")

    grid, pm = portfolio_loss_distribution(p)
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Bar(x=grid, y=pm))
    fig.update_layout(title="Exact portfolio loss distribution", xaxis_title="Loss L (USD M)",
                      yaxis_title="Probability", yaxis_type="log", height=350)
    c1.plotly_chart(fig, use_container_width=True)
    exc = 1 - np.cumsum(pm) + pm                      # P(L >= x)
    fig2 = go.Figure(go.Scatter(x=grid, y=exc, mode="lines"))
    fig2.add_vline(x=T, line_dash="dash", annotation_text="T")
    fig2.update_layout(title="Exceedance curve P(L >= x)", xaxis_title="x (USD M)",
                       yaxis_title="Probability", yaxis_type="log", height=350)
    c2.plotly_chart(fig2, use_container_width=True)
    footer(sc, seed, f"| budget {n:,} | method {pretty(meth)}")

# ---------------------------------------------------------------- Tab 2
with tab2:
    st.subheader("Method comparison (measured, not assumed)")
    path = os.path.join(RESULTS, "benchmark.csv")
    if "live" in st.session_state:
        df, source = st.session_state["live"], "live quick run"
    elif os.path.exists(path):
        df, source = pd.read_csv(path), "pre-computed results/benchmark.csv"
    else:
        df, source = None, None
    c1, c2 = st.columns(2)
    metric = c1.selectbox("Metric", METRICS, format_func=lambda m: METRIC_LABEL[m], index=4)
    scen2 = c2.selectbox("Scenario ", list(SCENARIOS))
    if st.button("Run live comparison (quick, ~1 min)"):
        bar = st.progress(0.0, text="running")
        steps = {"i": 0}

        def prog(msg):
            steps["i"] += 1
            bar.progress(min(steps["i"] / 3, 1.0), text=msg)
        st.session_state["live"] = benchmark.run([scen2], benchmark.QUICK_BUDGETS, 10, progress=prog)
        st.rerun()
    if df is None:
        st.info("No results yet - click the button or run `python -m quantumrisk.benchmark`.")
    else:
        st.caption(f"Source: {source}")
        d = df[(df.metric == metric) & (df.scenario == scen2)]
        if d.empty:
            st.warning("No rows for this scenario in the current results.")
        else:
            fig = go.Figure()
            for m in method_names():
                x = d[d.method == m].sort_values("budget")
                fig.add_trace(go.Scatter(x=x.budget, y=x.rmse, mode="lines+markers", name=pretty(m)))
            fig.update_layout(xaxis_type="log", yaxis_type="log", xaxis_title="Samples (= model evaluations)",
                              yaxis_title="RMSE vs exact (lower is better)", height=420)
            st.plotly_chart(fig, use_container_width=True)
            bmax = d.budget.max()
            t = d[d.budget == bmax].copy()
            t["method"] = t.method.map(pretty)
            t["efficiency (rmse^2 x time)"] = t.rmse ** 2 * t.runtime_s
            st.markdown(f"**Table at budget {bmax:,}**")
            st.dataframe(t[["method", "rmse", "mean_ci_width", "ci_coverage", "runtime_s", "evaluations",
                            "efficiency (rmse^2 x time)"]].sort_values("rmse"), hide_index=True)
            ok = t[t.rmse > 0]
            if not ok.empty:
                w1 = ok.loc[ok.rmse.idxmin()]
                w2 = ok.loc[ok["efficiency (rmse^2 x time)"].idxmin()]
                st.success(f"Winner at equal samples ({bmax:,}): **{w1.method}** (RMSE {w1.rmse:.3g}). "
                           f"Winner at equal wall-time (lowest rmse^2 x runtime): **{w2.method}**.")
                qi = ok[ok.method.str.startswith("Quantum")]
                if w1.method.startswith("Quantum"):
                    st.info("A quantum-inspired variant has the lowest error here, but this is a classical "
                            "simulation on synthetic data - not evidence of quantum advantage.")
                else:
                    best_qi = qi.loc[qi.rmse.idxmin()]
                    st.info(f"The best quantum-inspired variant ({best_qi.method}) did NOT beat the winner "
                            "in this comparison. We report what was measured.")
    st.markdown("**Low-rank (tensor-train style) ablation** - yearly joint pmf of the two countries")
    st.dataframe(pd.DataFrame(lowrank.approximation_report(SCENARIOS[scen2])), hide_index=True)
    footer(scen2, "1000-1029 (benchmark)")

# ---------------------------------------------------------------- Tab 3
with tab3:
    st.subheader("What is modelled")
    st.markdown("""
- Two countries, each with USD 80M principal = USD 70M earthquake bond + USD 10M rain bond, 3-year term.
- Earthquake severity levels 0-4 per country-year pay 0/10/25/50/100% of USD 70M; cumulative cap USD 70M.
- A shared regional shock hits both countries at the same level; rain triggers once per term (optionally shared).
- Exact answers come from enumeration (capped term-state convolution). Estimators are compared against them.
- Methods: Monte Carlo, scrambled Sobol, stratified (Latin hypercube), importance sampling, and a
  **quantum-inspired (classical simulation)** low-rank importance-sampling proposal (rank 1, 2, 3, full).

**Assumptions / data:** all probabilities are **synthetic test fixtures, not forecasts**; they are not official
ADB reference values. Portfolio-size scaling and equal-wall-time tables are simplified (see README).
""")
    st.warning("**Disclaimer:** estimates are not guaranteed payouts. Expert review is required before any financial "
               "decision. This tool supports analysis only and does not price or issue insurance instruments.")
    st.error("**No quantum advantage is claimed.** The 'quantum-inspired' method runs on a normal CPU. Any comparison "
             "shown is measured on a small synthetic problem; it may legitimately fail to beat strong classical baselines.")
    st.subheader("Downloads")
    for fn, label in (("benchmark.csv", "Benchmark results CSV"), ("exact_reference.json", "Exact reference JSON"),
                      ("run_manifest.json", "Run manifest JSON")):
        fp = os.path.join(RESULTS, fn)
        if os.path.exists(fp):
            with open(fp, "rb") as f:
                st.download_button(label, f.read(), file_name=fn)
    ex_all = {k: exact_metrics(v) for k, v in SCENARIOS.items()}
    lines = ["# QuantumRisk AI - one-page report", f"Model version {MODEL_VERSION}. Data source: synthetic.", "",
             "## Exact reference values (synthetic)", ""]
    lines.append("| scenario | " + " | ".join(METRICS) + " |")
    lines.append("|---|" + "---|" * len(METRICS))
    for k, v in ex_all.items():
        lines.append(f"| {k} | " + " | ".join(fmt(v[m]) for m in METRICS) + " |")
    lines += ["", "No quantum advantage is claimed. Estimates are not guaranteed payouts; expert review is required."]
    st.download_button("One-page report (Markdown)", "\n".join(lines), file_name="report.md")
    footer("all", "n/a")
