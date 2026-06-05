"""
app.py
------
AlphaLens Streamlit dashboard -- four-tab research interface.

  Tab 1: Signal Explorer
    IC tear sheet, rolling IC chart, signal decay curve.

  Tab 2: Regime Alpha Lab
    IC by regime bar chart, regime timeline, regime-split table.

  Tab 3: Fama-MacBeth Results
    Coefficient table, sentiment alpha finding, robustness notes.

  Tab 4: Portfolio Backtest
    Equity curve vs benchmark, cost sensitivity chart, regime-split table.

Run:
  streamlit run app.py
"""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

from src.config import DATA_SIGNALS, DATA_RAW, TICKERS

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AlphaLens Research Dashboard",
    page_icon=":bar_chart:",
    layout="wide",
)

try:
    import plotly.graph_objects as go
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_parquet(path, index_col=None):
    p = Path(path)
    if not p.exists():
        return None
    try:
        df = pd.read_parquet(p)
        if index_col and index_col in df.columns:
            df = df.set_index(index_col)
        return df
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_ic_summary():
    df = load_parquet(DATA_SIGNALS / "ic_results.parquet")
    if df is None or "ic" not in df.columns:
        return None
    sig_col = next((c for c in ["signal", "signal_name"] if c in df.columns), None)
    hor_col = "horizon" if "horizon" in df.columns else None
    if sig_col is None or hor_col is None:
        return None

    rows = []
    for (sig, h), grp in df.groupby([sig_col, hor_col]):
        vals = grp["ic"].dropna()
        if not len(vals):
            continue
        mean  = vals.mean()
        std   = vals.std()
        n     = len(vals)
        icir  = mean / std if std > 0 else np.nan
        tstat = mean / (std / n**0.5) if std > 0 else np.nan
        rows.append({
            "signal":  sig,
            "horizon": int(h),
            "mean_ic": mean,
            "icir":    icir,
            "t_stat":  tstat,
            "n_obs":   n,
        })
    return pd.DataFrame(rows) if rows else None


@st.cache_data(show_spinner=False)
def load_fm_results():
    """
    Try to reconstruct FM results from the raw panel.
    Falls back to a placeholder if the computation fails.
    """
    try:
        from scipy import stats as sp_stats

        signal = load_parquet(DATA_SIGNALS / "composite_signal.parquet")
        prices = load_parquet(DATA_RAW / "prices" / "stock_prices.parquet")
        fwd    = load_parquet(DATA_RAW / "prices" / "fwd_returns_5d.parquet")

        if signal is None or prices is None or fwd is None:
            return None

        # Normalise MultiIndex columns
        for df in [signal, prices, fwd]:
            if isinstance(df.columns, pd.MultiIndex):
                if "Close" in df.columns.get_level_values(0):
                    df.__class__ = pd.DataFrame  # not ideal but avoids re-assign
        if isinstance(prices.columns, pd.MultiIndex):
            prices = prices["Close"] if "Close" in prices.columns.get_level_values(0) \
                     else prices.droplevel(0, axis=1)
        if isinstance(fwd.columns, pd.MultiIndex):
            fwd = fwd["Close"] if "Close" in fwd.columns.get_level_values(0) \
                  else fwd.droplevel(0, axis=1)
        if isinstance(signal.columns, pd.MultiIndex):
            signal.columns = signal.columns.droplevel(0)

        tickers = [t for t in TICKERS if t in prices.columns]
        signal  = signal[[t for t in tickers if t in signal.columns]]
        fwd     = fwd[[t for t in tickers if t in fwd.columns]]

        momentum  = prices.pct_change(21).shift(2)
        vol       = prices.pct_change().rolling(21, min_periods=10).std().shift(1)
        log_size  = np.log(prices.clip(lower=1e-6))

        panel = []
        for date in signal.index.intersection(fwd.index):
            for ticker in tickers:
                row = {
                    "date":      date,
                    "ticker":    ticker,
                    "sentiment": signal.at[date, ticker] if ticker in signal.columns else np.nan,
                    "fwd":       fwd.at[date, ticker]    if ticker in fwd.columns    else np.nan,
                    "momentum":  momentum.at[date, ticker] if ticker in momentum.columns else np.nan,
                    "vol":       vol.at[date, ticker]     if ticker in vol.columns     else np.nan,
                    "log_size":  log_size.at[date, ticker] if ticker in log_size.columns else np.nan,
                }
                panel.append(row)

        df = pd.DataFrame(panel).dropna()
        if len(df) < 20:
            return None

        x_cols = ["sentiment", "momentum", "vol", "log_size"]
        coef_s = {c: [] for c in x_cols}

        for date, grp in df.groupby("date"):
            if len(grp) < len(x_cols) + 2:
                continue
            X = np.column_stack([np.ones(len(grp))] + [grp[c].values for c in x_cols])
            y = grp["fwd"].values
            try:
                coefs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                for i, c in enumerate(x_cols):
                    coef_s[c].append(coefs[i + 1])
            except Exception:
                pass

        T    = len(coef_s["sentiment"])
        rows = []
        for col in x_cols:
            b    = np.array(coef_s[col])
            if len(b) < 3:
                continue
            mean = b.mean()
            std  = b.std()
            n    = len(b)

            # Newey-West (3 lags)
            resid  = b - mean
            nw_var = np.dot(resid, resid) / (n * n)
            for lag in range(1, 4):
                w = 1 - lag / 4
                nw_var += 2 * w * np.dot(resid[lag:], resid[:-lag]) / (n * n)
            se     = max(nw_var, 1e-12)**0.5
            tstat  = mean / se
            pval   = 2 * sp_stats.t.sf(abs(tstat), df=n - 1)
            rows.append({"variable": col, "coef": mean,
                         "t_stat": tstat, "p_value": pval, "n_dates": T})

        return pd.DataFrame(rows).set_index("variable") if rows else None

    except Exception:
        return None


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def fmt_metric(x, fmt="+.3f", na="n/a"):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return na
    return format(x, fmt)


def color_ic(val):
    if not isinstance(val, (int, float)) or not np.isfinite(val):
        return ""
    if abs(val) >= 0.05:
        return "background-color: #c8e6c9"
    if abs(val) >= 0.03:
        return "background-color: #fff9c4"
    return ""


def pct_fmt(x):
    return f"{x:.1%}" if np.isfinite(x) else "n/a"


# ---------------------------------------------------------------------------
# TAB 1: Signal Explorer
# ---------------------------------------------------------------------------
def tab_signal_explorer():
    st.header("Signal Explorer")

    ic_summary = load_ic_summary()
    ic_full    = load_parquet(DATA_SIGNALS / "ic_results.parquet")
    decay_df   = load_parquet(DATA_SIGNALS / "decay_results.parquet")
    roll_ic    = load_parquet(DATA_SIGNALS / "rolling_ic.parquet")

    # IC Summary Table
    st.subheader("IC Tear Sheet")
    if ic_summary is not None:
        display = ic_summary.copy()
        display["mean_ic"] = display["mean_ic"].map(lambda x: f"{x:>+.4f}")
        display["icir"]    = display["icir"].map(lambda x: f"{x:>+.3f}" if np.isfinite(x) else "n/a")
        display["t_stat"]  = display["t_stat"].map(lambda x: f"{x:>+.2f}"  if np.isfinite(x) else "n/a")
        st.dataframe(display, use_container_width=True)

        st.caption("IC > 0.05, ICIR > 0.5: strong signal. IC 0.03-0.05, ICIR 0.3-0.5: meaningful.")
    else:
        st.info("IC results not available. Run `py notebooks/07_ic_analysis.py` first.")

    col1, col2 = st.columns(2)

    # Rolling IC chart
    with col1:
        st.subheader("Rolling 63-Day IC")
        if roll_ic is not None and "rolling_ic" in roll_ic.columns and HAS_PLOTLY:
            data = roll_ic["rolling_ic"].dropna()
            fig  = go.Figure()
            fig.add_trace(go.Scatter(
                x=data.index, y=data.values,
                mode="lines", name="Rolling IC (63d)",
                line=dict(color="#1565C0", width=2),
            ))
            fig.add_hline(y=0,    line_dash="dash", line_color="black", line_width=1)
            fig.add_hline(y=0.05, line_dash="dot",  line_color="green", line_width=1,
                          annotation_text="IC=0.05 target")
            fig.update_layout(
                title="63-Day Rolling IC (Composite Signal, 5D Horizon)",
                xaxis_title="Date", yaxis_title="IC",
                height=350, margin=dict(t=40, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)
        elif roll_ic is not None:
            data = roll_ic["rolling_ic"].dropna() if "rolling_ic" in roll_ic.columns else pd.Series()
            if len(data):
                st.line_chart(data)
        else:
            st.info("Rolling IC not available. Run `py notebooks/11_factor_tearsheet.py`.")

    # Signal decay chart
    with col2:
        st.subheader("Signal Decay Curve")
        if decay_df is not None and "mean_ic" in decay_df.columns and HAS_PLOTLY:
            valid = decay_df.dropna(subset=["mean_ic"])
            fig   = go.Figure()
            fig.add_trace(go.Scatter(
                x=valid["horizon"], y=valid["mean_ic"],
                mode="lines+markers", name="Mean IC",
                line=dict(color="#2e7d32", width=2),
                marker=dict(size=6),
            ))
            fig.add_hline(y=0, line_dash="dash", line_color="black", line_width=1)
            fig.update_layout(
                title="IC vs Holding Period (Signal Decay)",
                xaxis_title="Horizon (trading days)",
                yaxis_title="Mean IC",
                height=350, margin=dict(t=40, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)
        elif decay_df is not None:
            valid = decay_df.set_index("horizon")["mean_ic"].dropna()
            st.line_chart(valid)
        else:
            st.info("Decay results not available. Run `py notebooks/10_signal_decay.py`.")


# ---------------------------------------------------------------------------
# TAB 2: Regime Alpha Lab
# ---------------------------------------------------------------------------
def tab_regime_alpha():
    st.header("Regime Alpha Lab")

    regime_ic     = load_parquet(DATA_SIGNALS / "regime_ic.parquet")
    regime_labels = load_parquet(DATA_SIGNALS / "regime_labels.parquet")

    col1, col2 = st.columns([2, 1])

    # Regime IC bar chart
    with col1:
        st.subheader("IC by Market Regime")
        if regime_ic is not None and "regime" in regime_ic.columns and "ic" in regime_ic.columns:
            rows = []
            for r_name in ["Bull", "Bear", "Crisis"]:
                vals = regime_ic[regime_ic["regime"] == r_name]["ic"].dropna()
                if len(vals):
                    rows.append({"Regime": r_name,
                                 "Mean IC": vals.mean(),
                                 "N days": len(vals)})

            if rows and HAS_PLOTLY:
                rdf  = pd.DataFrame(rows)
                colors = {"Bull": "#43a047", "Bear": "#fb8c00", "Crisis": "#e53935"}
                fig  = go.Figure(go.Bar(
                    x=rdf["Regime"],
                    y=rdf["Mean IC"],
                    marker_color=[colors.get(r, "#888") for r in rdf["Regime"]],
                    text=rdf["Mean IC"].map(lambda x: f"{x:+.4f}"),
                    textposition="outside",
                ))
                fig.add_hline(y=0, line_dash="dash", line_color="black")
                fig.update_layout(
                    title="Composite Signal IC by VIX Regime (5D Horizon)",
                    yaxis_title="Mean IC", height=350,
                    margin=dict(t=40, b=40),
                )
                st.plotly_chart(fig, use_container_width=True)
            elif rows:
                st.dataframe(pd.DataFrame(rows))
        else:
            st.info("Regime IC not available. Run `py notebooks/09_regime_conditional_alpha.py`.")

    # Regime stats summary
    with col2:
        st.subheader("Regime Summary")
        if regime_labels is not None and "regime" in regime_labels.columns:
            counts = regime_labels["regime"].value_counts()
            total  = len(regime_labels)
            for r_name in ["Bull", "Bear", "Crisis"]:
                cnt = counts.get(r_name, 0)
                pct = cnt / total
                st.metric(
                    label=r_name,
                    value=f"{cnt} days",
                    delta=pct_fmt(pct),
                )
            st.caption("VIX thresholds: Bull < 20, Bear 20-30, Crisis >= 30")
        else:
            st.info("Regime labels not available. Run notebook 09.")

    # Regime timeline
    st.subheader("Regime Timeline")
    if regime_labels is not None and "regime" in regime_labels.columns and HAS_PLOTLY:
        r_map    = {"Bull": 0, "Bear": 1, "Crisis": 2}
        reg_num  = regime_labels["regime"].map(r_map).dropna()

        fig = go.Figure(go.Scatter(
            x=reg_num.index,
            y=reg_num.values,
            mode="lines",
            line=dict(color="#9c27b0", width=1),
            fill="tozeroy",
        ))
        fig.update_layout(
            title="Market Regime Over Time (0=Bull, 1=Bear, 2=Crisis)",
            xaxis_title="Date",
            yaxis=dict(tickvals=[0, 1, 2], ticktext=["Bull", "Bear", "Crisis"]),
            height=200, margin=dict(t=40, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 3: Fama-MacBeth Results
# ---------------------------------------------------------------------------
def tab_fama_macbeth():
    st.header("Fama-MacBeth Results")

    st.markdown("""
**Purpose:** Fama-MacBeth tests whether the sentiment signal predicts returns
*after controlling for known risk factors* — momentum, volatility, and size.
A statistically significant sentiment coefficient (|t| > 2.0) confirms the signal
contains *independent information* beyond existing factor exposures.
""")

    with st.spinner("Computing Fama-MacBeth regression..."):
        fm = load_fm_results()

    if fm is not None:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.subheader("Coefficient Table (Newey-West t-stats, 3 lags)")
            display = fm.copy()
            display["coef"]    = display["coef"].map(lambda x: f"{x:>+.6f}")
            display["t_stat"]  = display["t_stat"].map(
                lambda x: f"{x:>+.3f}" + (" **" if abs(x) > 2.0 else " *" if abs(x) > 1.65 else "")
                if np.isfinite(x) else "n/a"
            )
            display["p_value"] = display["p_value"].map(
                lambda x: f"{x:.4f}" if np.isfinite(x) else "n/a"
            )
            st.dataframe(display[["coef", "t_stat", "p_value"]], use_container_width=True)
            st.caption("** = |t| > 2.0 (significant).  * = |t| > 1.65 (marginal).")

        with col2:
            sent_t = fm.loc["sentiment", "t_stat"] if "sentiment" in fm.index else np.nan
            if np.isfinite(sent_t):
                if abs(sent_t) > 2.0:
                    st.success(f"Sentiment t = {sent_t:+.3f}\n\nSignal survives controls.")
                else:
                    st.warning(f"Sentiment t = {sent_t:+.3f}\n\nNot yet significant.")
            else:
                st.info("Sentiment t-stat: n/a (sparse data)")

        # Interpretation
        st.subheader("Interpretation")
        st.markdown("""
- **Sentiment coefficient > 0 with |t| > 2.0:** The signal carries independent
  predictive power for 5D returns after removing momentum, volatility, and size effects.
  This is the headline finding.
- **Sentiment t < 2.0:** The signal may be capturing an existing factor exposure.
  Collect more data (full GDELT range) before drawing conclusions.
- **Controls:** Momentum, volatility, and log-price are standard risk adjustments
  in cross-sectional return prediction.

> *With the current 5-day GDELT window, the panel has very few dates.
> Fama-MacBeth requires at least 30+ cross-sectional regressions to produce
> reliable Newey-West standard errors. Run full GDELT collection for valid results.*
""")
    else:
        st.info("""
Fama-MacBeth results not yet available.

To generate them:
1. Run `py notebooks/06_signal_construction.py`
2. Run `py notebooks/08_fama_macbeth.py`

Results require overlapping signal and forward-return dates.
With the 5-day GDELT test window, run `COLLECT_FULL_RANGE=True` in notebook 05 first.
""")


# ---------------------------------------------------------------------------
# TAB 4: Portfolio Backtest
# ---------------------------------------------------------------------------
def tab_portfolio_backtest():
    st.header("Portfolio Backtest")

    bt_df   = load_parquet(DATA_SIGNALS / "backtest_results.parquet")
    cs_df   = load_parquet(DATA_SIGNALS / "cost_sensitivity.parquet")
    rp_df   = load_parquet(DATA_SIGNALS / "regime_portfolio.parquet")

    # Equity curve
    st.subheader("Equity Curve: Long-Short vs Benchmark")
    if bt_df is not None and "gross_ret" in bt_df.columns:
        gross = bt_df["gross_ret"].dropna()
        net   = bt_df["net_ret"].dropna()   if "net_ret"   in bt_df.columns else gross
        bench = bt_df.get("bench_ret", bt_df.get("spy_ret", pd.Series(dtype=float)))
        bench = bench.dropna()

        cum_gross = (1 + gross).cumprod()
        cum_net   = (1 + net).cumprod()
        cum_bench = (1 + bench).cumprod() if len(bench) else pd.Series(dtype=float)

        if HAS_PLOTLY:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=cum_gross.index, y=cum_gross.values,
                name="Gross L/S", line=dict(color="#1565C0", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=cum_net.index, y=cum_net.values,
                name="Net L/S (10 bps)", line=dict(color="#0d47a1", width=2, dash="dash"),
            ))
            if len(cum_bench):
                fig.add_trace(go.Scatter(
                    x=cum_bench.index, y=cum_bench.values,
                    name="Equal-wt Bench", line=dict(color="#e53935", width=1.5),
                ))
            fig.update_layout(
                title="Cumulative Return: Long-Short Portfolio",
                xaxis_title="Date", yaxis_title="Cumulative Return",
                height=380, margin=dict(t=40, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            curves = pd.DataFrame({"Gross L/S": cum_gross, "Net L/S": cum_net})
            if len(cum_bench):
                curves["Benchmark"] = cum_bench
            st.line_chart(curves)

        # Performance metrics
        col1, col2, col3 = st.columns(3)

        def sh(r):
            r = r.dropna()
            if len(r) < 5 or r.std() == 0:
                return np.nan
            return r.mean() * 252 / (r.std() * np.sqrt(252))

        def mdd(r):
            cum = (1 + r.dropna()).cumprod()
            return ((cum - cum.cummax()) / cum.cummax()).min()

        with col1:
            st.metric("Gross Sharpe", fmt_metric(sh(gross)))
            st.metric("Net Sharpe (10 bps)", fmt_metric(sh(net)))
        with col2:
            st.metric("Gross Ann. Return", pct_fmt(gross.mean() * 252))
            st.metric("Net Ann. Return",   pct_fmt(net.mean() * 252))
        with col3:
            st.metric("Gross Max DD", pct_fmt(mdd(gross)))
            st.metric("Net Max DD",   pct_fmt(mdd(net)))
    else:
        st.info("Backtest results not available. Run `py notebooks/12_longshort_backtest.py`.")

    # Cost sensitivity chart
    st.subheader("Cost Sensitivity")
    if cs_df is not None and "net_sharpe" in cs_df.columns and HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=cs_df["cost_bps"], y=cs_df["net_sharpe"],
            mode="lines+markers",
            line=dict(color="#6a1b9a", width=2),
            marker=dict(size=6),
        ))
        fig.add_hline(y=0, line_dash="dash", line_color="black")
        fig.update_layout(
            title="Net Sharpe vs Transaction Cost",
            xaxis_title="Cost (bps)", yaxis_title="Net Sharpe",
            height=300, margin=dict(t=40, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)
    elif cs_df is not None:
        st.dataframe(cs_df)
    else:
        st.info("Cost sensitivity not available. Run `py notebooks/13_cost_sensitivity.py`.")

    # Regime-split performance
    st.subheader("Regime-Aware vs Flat Strategy")
    if rp_df is not None and "flat_pnl" in rp_df.columns:
        def stats_dict(r, label):
            r = r.dropna()
            if len(r) < 5:
                return {"Strategy": label, "Ann. Return": "n/a",
                        "Sharpe": "n/a", "Max DD": "n/a"}
            ann_r = r.mean() * 252
            ann_v = r.std() * np.sqrt(252)
            sh    = ann_r / ann_v if ann_v > 0 else np.nan
            cum   = (1 + r).cumprod()
            dd    = ((cum - cum.cummax()) / cum.cummax()).min()
            return {"Strategy": label,
                    "Ann. Return": pct_fmt(ann_r),
                    "Sharpe": fmt_metric(sh),
                    "Max DD": pct_fmt(dd)}

        rows = [
            stats_dict(rp_df["flat_pnl"],   "Flat L/S"),
            stats_dict(rp_df["regime_pnl"], "Regime-Aware L/S"),
        ]
        if "bench_pnl" in rp_df.columns:
            rows.append(stats_dict(rp_df["bench_pnl"], "Equal-wt Bench"))
        st.dataframe(pd.DataFrame(rows).set_index("Strategy"), use_container_width=True)

        st.caption(
            "Regime-Aware: Bull x1.0, Bear x0.5, Crisis x0.0 signal weighting. "
            "Costs at 10 bps per unit turnover."
        )

        if HAS_PLOTLY:
            cum_flat   = (1 + rp_df["flat_pnl"].dropna()).cumprod()
            cum_regime = (1 + rp_df["regime_pnl"].dropna()).cumprod()
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=cum_flat.index, y=cum_flat.values,
                name="Flat L/S", line=dict(color="#1565C0"),
            ))
            fig.add_trace(go.Scatter(
                x=cum_regime.index, y=cum_regime.values,
                name="Regime-Aware", line=dict(color="#43a047", dash="dash"),
            ))
            fig.update_layout(
                title="Flat vs Regime-Aware Cumulative Return",
                height=300, margin=dict(t=40, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Regime portfolio not available. Run `py notebooks/14_regime_portfolio.py`.")


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
st.title("AlphaLens: Alternative Data Signal Research Dashboard")
st.markdown(
    "Sentiment signals from SEC 8-K earnings calls (FinBERT) and GDELT news tone, "
    f"validated across a {len(TICKERS)}-stock universe."
)

with st.sidebar:
    st.header("AlphaLens")
    st.write("**Universe:**", ", ".join(TICKERS[:5]) + f"... (+{len(TICKERS)-5})")
    st.write("**Signals:** FinBERT (earnings), GDELT (news)")
    st.write("**Validation:** IC analysis, Fama-MacBeth")

    st.markdown("---")
    st.subheader("Data Status")
    status_items = [
        ("Composite signal",   DATA_SIGNALS / "composite_signal.parquet"),
        ("IC results",         DATA_SIGNALS / "ic_results.parquet"),
        ("Regime labels",      DATA_SIGNALS / "regime_labels.parquet"),
        ("Decay results",      DATA_SIGNALS / "decay_results.parquet"),
        ("Backtest PnL",       DATA_SIGNALS / "backtest_results.parquet"),
        ("Cost sensitivity",   DATA_SIGNALS / "cost_sensitivity.parquet"),
        ("Regime portfolio",   DATA_SIGNALS / "regime_portfolio.parquet"),
    ]
    for label, path in status_items:
        icon = "ok" if Path(path).exists() else "missing"
        st.write(f"{'[ok]' if icon == 'ok' else '[--]'} {label}")

    st.markdown("---")
    st.caption("Run order: notebooks 01 -> 15, then `streamlit run app.py`")

tab1, tab2, tab3, tab4 = st.tabs([
    "Signal Explorer",
    "Regime Alpha Lab",
    "Fama-MacBeth Results",
    "Portfolio Backtest",
])

with tab1:
    tab_signal_explorer()

with tab2:
    tab_regime_alpha()

with tab3:
    tab_fama_macbeth()

with tab4:
    tab_portfolio_backtest()
