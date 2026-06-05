"""
08_fama_macbeth.py
------------------
Fama-MacBeth cross-sectional regression to test whether sentiment
carries independent information beyond known risk factors.

Methodology:
  For each date t, run OLS: fwd_return = a + b*sentiment + controls + e
  Then take the time-series mean of the b coefficients and test
  whether mean(b) / se(mean(b)) > 2.0 (Newey-West standard errors).

Controls:
  momentum   -- 21-day price return lagged 2 days (avoids overlap)
  volatility -- 21-day rolling std of daily returns
  log_size   -- log(price) as a proxy for market cap rank

Inputs:
  data/signals/composite_signal.parquet
  data/raw/prices/stock_prices.parquet
  data/raw/prices/fwd_returns_5d.parquet   (5D is the primary horizon)

Outputs:
  Prints regression table with Newey-West t-stats.

Run:
  py notebooks/08_fama_macbeth.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.config import DATA_RAW, DATA_SIGNALS, TICKERS

PRIMARY_HORIZON = 5   # 5-day forward return for main regression
NW_LAGS = 3           # Newey-West lag truncation


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_prices() -> pd.DataFrame:
    df = pd.read_parquet(DATA_RAW / "prices" / "stock_prices.parquet")
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            df = df["Close"]
        else:
            df = df.droplevel(0, axis=1)
    return df[[t for t in TICKERS if t in df.columns]]


def load_fwd(horizon: int) -> pd.DataFrame | None:
    path = DATA_RAW / "prices" / f"fwd_returns_{horizon}d.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            df = df["Close"]
        else:
            df = df.droplevel(0, axis=1)
    return df[[t for t in TICKERS if t in df.columns]]


def load_signal(name: str) -> pd.DataFrame | None:
    path = DATA_SIGNALS / f"{name}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(0)
    return df[[t for t in TICKERS if t in df.columns]]


# ---------------------------------------------------------------------------
# Control variable construction
# ---------------------------------------------------------------------------
def build_controls(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    daily_ret = prices.pct_change()

    # Momentum: 21-day cumulative return, lagged by 2 days to avoid look-ahead
    momentum  = prices.pct_change(21).shift(2)

    # Volatility: 21-day rolling std of daily returns, lagged 1 day
    vol       = daily_ret.rolling(21, min_periods=10).std().shift(1)

    # Size proxy: log(price) — crude but accessible without market cap data
    log_size  = np.log(prices.clip(lower=1e-6))

    return {"momentum": momentum, "volatility": vol, "log_size": log_size}


# ---------------------------------------------------------------------------
# Build panel: (date, ticker) rows with all variables
# ---------------------------------------------------------------------------
def build_panel(
    signal: pd.DataFrame,
    fwd: pd.DataFrame,
    controls: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows = []
    common_dates = signal.index.intersection(fwd.index)

    for date in common_dates:
        for ticker in TICKERS:
            sent = signal.at[date, ticker] if ticker in signal.columns else np.nan
            ret  = fwd.at[date, ticker]    if ticker in fwd.columns    else np.nan

            row = {"date": date, "ticker": ticker, "sentiment": sent, "fwd_return": ret}
            for ctrl_name, ctrl_df in controls.items():
                row[ctrl_name] = ctrl_df.at[date, ticker] if ticker in ctrl_df.columns else np.nan

            rows.append(row)

    panel = pd.DataFrame(rows).dropna()
    panel["date"]   = pd.to_datetime(panel["date"])
    panel["ticker"] = panel["ticker"].astype("category")
    return panel


# ---------------------------------------------------------------------------
# Fama-MacBeth via rolling OLS (manual implementation)
# Falls back to manual if linearmodels is unavailable.
# ---------------------------------------------------------------------------
def fama_macbeth_manual(panel: pd.DataFrame, y_col: str, x_cols: list[str]) -> pd.DataFrame:
    """
    Manual Fama-MacBeth: OLS per date, then time-series average + Newey-West SE.
    Returns DataFrame with columns: coef, t_stat, p_value.
    """
    from scipy import stats as sp_stats

    coef_series = {col: [] for col in x_cols}
    dates_used  = []

    for date, grp in panel.groupby("date"):
        if len(grp) < len(x_cols) + 2:
            continue

        X = grp[x_cols].values
        y = grp[y_col].values

        # Add intercept
        X = np.column_stack([np.ones(len(X)), X])

        try:
            coefs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        except Exception:
            continue

        for i, col in enumerate(x_cols):
            coef_series[col].append(coefs[i + 1])  # skip intercept
        dates_used.append(date)

    if not dates_used:
        return pd.DataFrame(
            {"coef": np.nan, "t_stat": np.nan, "p_value": np.nan},
            index=x_cols,
        )

    results = []
    for col in x_cols:
        b = np.array(coef_series[col])
        T = len(b)
        mean_b = b.mean()

        # Newey-West variance estimator
        resid   = b - mean_b
        nw_var  = np.dot(resid, resid) / (T * T)
        for lag in range(1, NW_LAGS + 1):
            w         = 1 - lag / (NW_LAGS + 1)
            cov_lag   = np.dot(resid[lag:], resid[:-lag]) / (T * T)
            nw_var   += 2 * w * cov_lag

        se     = np.sqrt(max(nw_var, 1e-12))
        t_stat = mean_b / se
        p_val  = 2 * sp_stats.t.sf(abs(t_stat), df=T - 1)

        results.append({"variable": col, "coef": mean_b, "t_stat": t_stat, "p_value": p_val, "n_dates": T})

    return pd.DataFrame(results).set_index("variable")


def fama_macbeth_linearmodels(panel: pd.DataFrame, y_col: str, x_cols: list[str]) -> pd.DataFrame | None:
    try:
        import statsmodels.api as sm
        from linearmodels import FamaMacBeth

        panel_idx = panel.set_index(["date", "ticker"])
        y = panel_idx[y_col]
        X = sm.add_constant(panel_idx[x_cols])

        mod = FamaMacBeth(y, X)
        res = mod.fit(cov_type="kernel")  # kernel = Newey-West

        out = pd.DataFrame({
            "coef":    res.params,
            "t_stat":  res.tstats,
            "p_value": res.pvalues,
            "n_dates": len(panel["date"].unique()),
        }).drop(index="const", errors="ignore")
        return out

    except ImportError:
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("AlphaLens -- Fama-MacBeth Regression")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    signal  = load_signal("composite_signal")
    fwd     = load_fwd(PRIMARY_HORIZON)
    prices  = load_prices()

    if signal is None:
        print("ERROR: composite_signal.parquet not found. Run notebook 06 first.")
        sys.exit(1)

    if fwd is None:
        print(f"ERROR: fwd_returns_{PRIMARY_HORIZON}d.parquet not found. Run notebook 01 first.")
        sys.exit(1)

    # Build controls
    print("Building control variables (momentum, volatility, log_size)...")
    controls = build_controls(prices)

    # Build panel
    print("Building (date x ticker) panel...")
    panel = build_panel(signal, fwd, controls)
    print(f"  Panel rows: {len(panel)}  ({panel['date'].nunique()} dates x up to {len(TICKERS)} tickers)")

    if len(panel) == 0:
        print()
        print("WARNING: Panel is empty -- no dates where signal and returns overlap.")
        print("         With the 5-day GDELT test set the signal only covers Feb 2024.")
        print("         The fwd_returns_5d.parquet covers 2020-2024 but signal is sparse.")
        print("         Run COLLECT_FULL_RANGE=True in notebook 05 for real results.")
        print()
        print("Showing what would be computed once data is available.")
        sys.exit(0)

    if panel["date"].nunique() < 10:
        print(f"  WARNING: Only {panel['date'].nunique()} dates -- Fama-MacBeth needs more.")
        print("           Results will be unreliable at this sample size.")

    x_cols = ["sentiment", "momentum", "volatility", "log_size"]

    # Try linearmodels first; fall back to manual
    print("\nRunning Fama-MacBeth regression...")
    results = fama_macbeth_linearmodels(panel, "fwd_return", x_cols)
    if results is not None:
        method = "linearmodels (Newey-West kernel)"
    else:
        results = fama_macbeth_manual(panel, "fwd_return", x_cols)
        method = "manual OLS + Newey-West SE"

    print(f"  Method: {method}")

    # Results table
    print()
    print("=" * 60)
    print(f"FAMA-MACBETH RESULTS  (dependent: {PRIMARY_HORIZON}D fwd return)")
    print("=" * 60)
    print(f"{'Variable':15s}  {'Coef':>10}  {'T-stat':>8}  {'P-value':>8}  {'Sig':>4}")
    print("-" * 55)
    for var, row in results.iterrows():
        sig = "***" if abs(row["t_stat"]) > 3 else "**" if abs(row["t_stat"]) > 2 else "*" if abs(row["t_stat"]) > 1.65 else ""
        print(f"{var:15s}  {row['coef']:>+10.6f}  {row['t_stat']:>+8.3f}  {row['p_value']:>8.4f}  {sig:>4}")

    print()
    print("Key finding: Is sentiment t-stat > 2.0 after controls?")
    if "sentiment" in results.index:
        sent_t = results.loc["sentiment", "t_stat"]
        if abs(sent_t) > 2.0:
            print(f"  YES -- sentiment t = {sent_t:+.3f}  Signal survives risk controls.")
        elif np.isfinite(sent_t):
            print(f"  NO  -- sentiment t = {sent_t:+.3f}  Signal may proxy a risk factor.")
        else:
            print("  INCONCLUSIVE -- not enough observations.")
    print()
    print("NOTE: Significance requires many dates. Run full GDELT collection")
    print("      (COLLECT_FULL_RANGE=True) before drawing conclusions.")
    print()
    print("Next: py notebooks/09_regime_conditional_alpha.py")
    print("=" * 60)
