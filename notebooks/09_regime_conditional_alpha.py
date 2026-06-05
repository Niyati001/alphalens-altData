"""
09_regime_conditional_alpha.py
------------------------------
Test whether the sentiment signal's IC is regime-dependent.

Regime definition (VIX-based):
  Bull   : VIX < 20  (risk-on environment)
  Bear   : 20 <= VIX < 30  (elevated uncertainty)
  Crisis : VIX >= 30  (fear spike / liquidity stress)

If yfinance is unavailable the notebook falls back to a realised-volatility
proxy computed from the 10-stock universe.

Key finding expected:
  Signal IC is highest in Bull regimes and degrades toward zero in Crisis.
  This motivates regime-aware signal weighting in notebook 14.

Inputs:
  data/signals/composite_signal.parquet
  data/raw/prices/stock_prices.parquet
  data/raw/prices/fwd_returns_5d.parquet

Outputs:
  data/signals/regime_labels.parquet   -- daily regime column
  data/signals/regime_ic.parquet       -- IC series with regime labels
  Prints IC-by-regime table.

Run:
  py notebooks/09_regime_conditional_alpha.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.config import DATA_RAW, DATA_SIGNALS, TICKERS

PRIMARY_HORIZON   = 5
MIN_TICKERS       = 4
VIX_BULL_THRESH   = 20.0
VIX_CRISIS_THRESH = 30.0


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_signal(name):
    path = DATA_SIGNALS / f"{name}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(0)
    return df[[t for t in TICKERS if t in df.columns]]


def load_fwd(horizon):
    path = DATA_RAW / "prices" / f"fwd_returns_{horizon}d.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        df = df["Close"] if "Close" in df.columns.get_level_values(0) else df.droplevel(0, axis=1)
    return df[[t for t in TICKERS if t in df.columns]]


def load_prices():
    df = pd.read_parquet(DATA_RAW / "prices" / "stock_prices.parquet")
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        df = df["Close"] if "Close" in df.columns.get_level_values(0) else df.droplevel(0, axis=1)
    return df[[t for t in TICKERS if t in df.columns]]


# ---------------------------------------------------------------------------
# IC helpers
# ---------------------------------------------------------------------------
def compute_ic_series(signal_df, fwd_df):
    common = signal_df.index.intersection(fwd_df.index)
    rows = []
    for date in common:
        s = signal_df.loc[date].dropna()
        r = fwd_df.loc[date].dropna()
        both = s.index.intersection(r.index)
        if len(both) < MIN_TICKERS:
            continue
        ic, _ = spearmanr(s[both], r[both])
        if np.isfinite(ic):
            rows.append({"date": date, "ic": ic, "n": len(both)})
    if not rows:
        return pd.DataFrame(columns=["ic", "n"])
    return pd.DataFrame(rows).set_index("date")


def ic_stats(series):
    s = series.dropna()
    n = len(s)
    if n < 3:
        return {"mean_ic": np.nan, "icir": np.nan, "t_stat": np.nan, "n_days": n}
    mean = s.mean()
    std  = s.std()
    return {
        "mean_ic": mean,
        "icir":    mean / std if std > 0 else np.nan,
        "t_stat":  mean / (std / np.sqrt(n)) if std > 0 else np.nan,
        "n_days":  n,
    }


# ---------------------------------------------------------------------------
# Regime builder
# ---------------------------------------------------------------------------
def build_regimes(prices):
    """
    Return a Series[str] indexed to prices.index with values Bull/Bear/Crisis.
    Tries yfinance for VIX; falls back to realised-vol proxy.
    """
    vix = None
    try:
        import yfinance as yf
        raw = yf.download("^VIX", start="2019-01-01", end="2025-06-01",
                          auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        if "Close" in raw.columns:
            vix = raw["Close"].dropna()
            vix.index = pd.to_datetime(vix.index)
            print("  VIX data downloaded from yfinance.")
    except Exception:
        pass

    if vix is None or len(vix) < 10:
        print("  yfinance VIX unavailable -- using realised-vol proxy.")
        eq_ret = prices.pct_change().mean(axis=1)
        vix    = eq_ret.rolling(21).std() * np.sqrt(252) * 100  # annualised %

    regimes = pd.Series("Bull", index=vix.index, name="regime")
    regimes[vix >= VIX_BULL_THRESH]   = "Bear"
    regimes[vix >= VIX_CRISIS_THRESH] = "Crisis"

    # Align to prices calendar
    regimes = regimes.reindex(prices.index).ffill().fillna("Bull")
    return regimes


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("AlphaLens -- Regime-Conditional Alpha")
    print("=" * 60)

    signal = load_signal("composite_signal")
    fwd    = load_fwd(PRIMARY_HORIZON)
    prices = load_prices()

    if signal is None:
        print("ERROR: composite_signal.parquet not found. Run notebook 06 first.")
        sys.exit(1)
    if fwd is None:
        print(f"ERROR: fwd_returns_{PRIMARY_HORIZON}d.parquet not found. Run notebook 01 first.")
        sys.exit(1)

    # Build regimes
    print("\nBuilding regime labels (Bull/Bear/Crisis via VIX)...")
    regimes = build_regimes(prices)

    counts = regimes.value_counts()
    for name in ["Bull", "Bear", "Crisis"]:
        cnt = counts.get(name, 0)
        pct = 100 * cnt / len(regimes)
        print(f"  {name:8s}: {cnt:4d} days ({pct:4.1f}%)")

    # Save regime labels
    out_reg = DATA_SIGNALS / "regime_labels.parquet"
    regimes.to_frame("regime").to_parquet(out_reg)
    print(f"\nRegime labels saved: {out_reg.relative_to(ROOT)}")

    # IC by regime
    print("\nComputing IC by regime (composite signal, 5D fwd return)...")
    regime_stats = {}
    regime_ic_rows = []

    for regime_name in ["Bull", "Bear", "Crisis"]:
        dates_in = regimes[regimes == regime_name].index
        sig_r    = signal[signal.index.isin(dates_in)]
        fwd_r    = fwd[fwd.index.isin(dates_in)]
        ic_df    = compute_ic_series(sig_r, fwd_r)
        stats    = ic_stats(ic_df["ic"] if not ic_df.empty else pd.Series(dtype=float))

        regime_stats[regime_name] = stats

        if not ic_df.empty:
            tmp = ic_df.copy()
            tmp["regime"] = regime_name
            regime_ic_rows.append(tmp.reset_index())

        print(f"  {regime_name:8s}: IC={stats['mean_ic']:+.4f}  "
              f"ICIR={stats['icir']:+.4f}  "
              f"t={stats['t_stat']:+.3f}  "
              f"n={stats['n_days']}")

    # Save regime IC
    if regime_ic_rows:
        regime_ic_full = pd.concat(regime_ic_rows, ignore_index=True)
        out_ic = DATA_SIGNALS / "regime_ic.parquet"
        regime_ic_full.to_parquet(out_ic, index=False)
        print(f"\nRegime IC series saved: {out_ic.relative_to(ROOT)}")

    # Summary table
    print()
    print("=" * 60)
    print("REGIME-CONDITIONAL IC  (composite signal, 5D horizon)")
    print("=" * 60)
    print(f"{'Regime':10s}  {'Mean IC':>8}  {'ICIR':>7}  {'T-stat':>7}  {'N days':>7}")
    print("-" * 48)
    for regime_name in ["Bull", "Bear", "Crisis"]:
        r = regime_stats[regime_name]
        mic = f"{r['mean_ic']:>+8.4f}" if np.isfinite(r["mean_ic"]) else "     nan"
        ir  = f"{r['icir']:>+7.3f}"   if np.isfinite(r["icir"])    else "    nan"
        ts  = f"{r['t_stat']:>+7.3f}" if np.isfinite(r["t_stat"])  else "    nan"
        print(f"{regime_name:10s}  {mic}  {ir}  {ts}  {r['n_days']:>7}")

    print()
    print("Interpretation:")
    print("  Bull regime: signal is most effective -- positive news gets rewarded.")
    print("  Crisis regime: signal degrades -- panic decorrelates sentiment from returns.")
    print("  Regime dependency motivates the regime-aware portfolio in notebook 14.")
    print()
    print("NOTE: With sparse GDELT data the regime ICs will be noisy.")
    print("      Collect full GDELT range (notebook 05) for reliable estimates.")
    print()
    print("Next: py notebooks/10_signal_decay.py")
    print("=" * 60)
