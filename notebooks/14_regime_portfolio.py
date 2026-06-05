"""
14_regime_portfolio.py
----------------------
Compare flat vs regime-aware long-short portfolio construction.

Regime-aware signal scaling:
  Bull   -> 100% signal weight  (full conviction, positive trend)
  Bear   -> 50%  signal weight  (reduce exposure, elevated risk)
  Crisis ->  0%  signal weight  (go flat, capital preservation)

The regime-aware strategy is expected to exhibit:
  - Similar or better Sharpe (avoids crisis drawdowns)
  - Lower maximum drawdown    (regime filter cuts worst episodes)
  - Slightly lower Bull-regime returns (smaller positions)

Inputs:
  data/signals/composite_signal.parquet
  data/signals/regime_labels.parquet    (from notebook 09)
  data/raw/prices/stock_prices.parquet

Outputs:
  data/signals/regime_portfolio.parquet  -- flat_pnl, regime_pnl, bench_pnl
  Prints performance comparison table.

Run:
  py notebooks/14_regime_portfolio.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.config import (DATA_RAW, DATA_SIGNALS, TICKERS,
                        TRANSACTION_COST_BPS, LONG_SHORT_QUANTILE)

REGIME_SCALE = {"Bull": 1.0, "Bear": 0.5, "Crisis": 0.0}
MIN_ACTIVE   = 4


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


def load_prices():
    df = pd.read_parquet(DATA_RAW / "prices" / "stock_prices.parquet")
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        df = df["Close"] if "Close" in df.columns.get_level_values(0) else df.droplevel(0, axis=1)
    return df[[t for t in TICKERS if t in df.columns]]


def load_regimes():
    path = DATA_SIGNALS / "regime_labels.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    return df["regime"] if "regime" in df.columns else None


# ---------------------------------------------------------------------------
# Portfolio helpers
# ---------------------------------------------------------------------------
def build_positions(signal_df, quantile=LONG_SHORT_QUANTILE):
    ranks  = signal_df.rank(axis=1, pct=True)
    long   = (ranks > (1 - quantile)).astype(float)
    short  = (ranks < quantile).astype(float)
    active = signal_df.notna().sum(axis=1)
    long[active  < MIN_ACTIVE] = 0.0
    short[active < MIN_ACTIVE] = 0.0
    long_n  = long.div(long.sum(axis=1).replace(0, np.nan),  axis=0).fillna(0)
    short_n = short.div(short.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return long_n - short_n


def pnl(positions, daily_ret, cost_bps=TRANSACTION_COST_BPS):
    gross = (positions.shift(1) * daily_ret).sum(axis=1)
    cost  = positions.diff().abs().sum(axis=1) * (cost_bps / 10_000)
    return gross - cost


def perf_stats(r_series, label):
    r = r_series.dropna()
    n = len(r)
    if n < 5:
        return {"label": label, "ann_ret": np.nan, "sharpe": np.nan,
                "max_dd": np.nan, "n_days": n}
    ann_r  = r.mean() * 252
    ann_v  = r.std()  * np.sqrt(252)
    sharpe = ann_r / ann_v if ann_v > 0 else np.nan
    cum    = (1 + r).cumprod()
    max_dd = ((cum - cum.cummax()) / cum.cummax()).min()
    return {"label": label, "ann_ret": ann_r, "sharpe": sharpe,
            "max_dd": max_dd, "n_days": n}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("AlphaLens -- Regime-Aware Portfolio")
    print("=" * 60)

    signal  = load_signal("composite_signal")
    prices  = load_prices()
    regimes = load_regimes()

    if signal is None:
        print("ERROR: composite_signal.parquet not found. Run notebook 06 first.")
        sys.exit(1)

    daily_ret = prices.pct_change()

    # Flat strategy
    print("\nBuilding flat long-short portfolio...")
    flat_pos = build_positions(signal)
    flat_pnl = pnl(flat_pos, daily_ret)

    # Regime-aware strategy
    if regimes is None:
        print("WARNING: regime_labels.parquet not found. Run notebook 09 first.")
        print("         Regime-aware portfolio will be identical to flat.")
        scale = pd.Series(1.0, index=signal.index)
    else:
        scale = regimes.reindex(signal.index).map(REGIME_SCALE).fillna(1.0)
        print("Regime scale factors: "
              + "  ".join(f"{k}={v}" for k, v in REGIME_SCALE.items()))

    print("Building regime-aware portfolio...")
    scaled_signal = signal.multiply(scale, axis=0)
    regime_pos    = build_positions(scaled_signal)
    regime_pnl_s  = pnl(regime_pos, daily_ret)

    # Benchmark (equal-weighted universe)
    bench = daily_ret.mean(axis=1)

    # Save
    out_df = pd.DataFrame({
        "flat_pnl":   flat_pnl,
        "regime_pnl": regime_pnl_s,
        "bench_pnl":  bench,
    })
    out = DATA_SIGNALS / "regime_portfolio.parquet"
    out_df.to_parquet(out)
    print(f"\nRegime portfolio PnL saved: {out.relative_to(ROOT)}")

    # Performance stats (full period)
    flat_s   = perf_stats(flat_pnl,   "Flat L/S")
    regime_s = perf_stats(regime_pnl_s, "Regime-Aware L/S")
    bench_s  = perf_stats(bench,       "Equal-wt Bench")

    # Per-regime breakdown
    print("\nPer-regime performance breakdown:")
    if regimes is not None:
        reg_aligned = regimes.reindex(signal.index).fillna("Bull")
        for regime_name in ["Bull", "Bear", "Crisis"]:
            mask = reg_aligned == regime_name
            f_r  = flat_pnl[mask].dropna()
            ra_r = regime_pnl_s[mask].dropna()

            def sh(r):
                if len(r) < 3 or r.std() == 0:
                    return np.nan
                return r.mean() * 252 / (r.std() * np.sqrt(252))

            f_sh  = sh(f_r)
            ra_sh = sh(ra_r)
            scale_val = REGIME_SCALE.get(regime_name, "?")
            f_sh_s  = f"{f_sh:>+6.3f}"  if np.isfinite(f_sh)  else "   nan"
            ra_sh_s = f"{ra_sh:>+6.3f}" if np.isfinite(ra_sh) else "   nan"
            print(f"  {regime_name:8s} (scale={scale_val:.1f}): n={mask.sum():4d}  "
                  f"Flat Sharpe={f_sh_s}  Regime Sharpe={ra_sh_s}")

    # Print comparison table
    print()
    print("=" * 60)
    print("FLAT vs REGIME-AWARE  (net of 10 bps)")
    print("=" * 60)
    print(f"{'Metric':22s}  {'Flat L/S':>12}  {'Regime-Aware':>12}  {'Bench':>12}")
    print("-" * 66)

    def f(x):
        return f"{x:>+12.4f}" if np.isfinite(x) else "         nan"

    for key, label in [("ann_ret", "Ann. Return"),
                       ("sharpe",  "Sharpe Ratio"),
                       ("max_dd",  "Max Drawdown")]:
        print(f"{label:22s}  {f(flat_s[key])}  {f(regime_s[key])}  {f(bench_s[key])}")

    print()
    print("Regime scaling logic:")
    for r_name, r_scale in REGIME_SCALE.items():
        print(f"  {r_name:8s}: signal x {r_scale:.1f}  "
              + ("(full position)" if r_scale == 1.0
                 else "(half position)" if r_scale == 0.5
                 else "(flat / no position)"))

    print()
    print("NOTE: These results will be more meaningful after full GDELT collection.")
    print("      Regime-aware alpha is most apparent in prolonged bear/crisis episodes.")
    print()
    print("Next: py notebooks/15_research_report.py")
    print("=" * 60)
