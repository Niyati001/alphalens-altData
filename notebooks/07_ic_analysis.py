"""
07_ic_analysis.py
-----------------
Information Coefficient (IC) analysis for each signal and forward-return horizon.

IC = Spearman rank correlation between signal and forward return,
computed cross-sectionally (across tickers) for each date.

Inputs:
  data/signals/composite_signal.parquet
  data/signals/gdelt_signal_norm.parquet
  data/signals/earnings_signal_norm.parquet
  data/raw/prices/fwd_returns_{h}d.parquet  for h in SIGNAL_HORIZONS

Outputs:
  data/signals/ic_results.parquet   -- IC series per signal per horizon
  Prints summary table: mean IC, ICIR, t-stat

Run:
  py notebooks/07_ic_analysis.py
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

from src.config import DATA_RAW, DATA_SIGNALS, TICKERS, SIGNAL_HORIZONS

MIN_TICKERS_FOR_IC = 4   # skip dates with fewer non-null tickers


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
def load_signal(name: str) -> pd.DataFrame | None:
    path = DATA_SIGNALS / f"{name}.parquet"
    if not path.exists():
        print(f"  WARNING: {name}.parquet not found — skipping.")
        return None
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(0)
    tickers = [t for t in TICKERS if t in df.columns]
    return df[tickers]


def load_fwd_returns(horizon: int) -> pd.DataFrame | None:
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
    tickers = [t for t in TICKERS if t in df.columns]
    return df[tickers]


# ---------------------------------------------------------------------------
# IC computation
# ---------------------------------------------------------------------------
def compute_ic_series(
    signal_df: pd.DataFrame,
    fwd_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Spearman IC series: one IC value per date.
    Returns DataFrame with columns [ic, n_tickers].
    """
    common_dates = signal_df.index.intersection(fwd_df.index)
    rows = []

    for date in common_dates:
        s = signal_df.loc[date].dropna()
        r = fwd_df.loc[date].dropna()
        common = s.index.intersection(r.index)

        if len(common) < MIN_TICKERS_FOR_IC:
            continue

        ic, _ = spearmanr(s[common], r[common])
        if np.isfinite(ic):
            rows.append({"date": date, "ic": ic, "n_tickers": len(common)})

    if not rows:
        return pd.DataFrame(columns=["date", "ic", "n_tickers"]).set_index("date")

    return pd.DataFrame(rows).set_index("date")


def ic_summary(ic_series: pd.Series) -> dict:
    if ic_series.empty or ic_series.dropna().empty:
        return {"mean_ic": np.nan, "icir": np.nan, "t_stat": np.nan, "n_obs": 0}
    s = ic_series.dropna()
    mean  = s.mean()
    std   = s.std()
    n     = len(s)
    icir  = mean / std if std > 0 else np.nan
    t_stat = mean / (std / np.sqrt(n)) if std > 0 else np.nan
    return {"mean_ic": mean, "icir": icir, "t_stat": t_stat, "n_obs": n}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("AlphaLens -- IC Analysis")
    print("=" * 60)

    # Load signals
    signals = {
        "composite": load_signal("composite_signal"),
        "gdelt":     load_signal("gdelt_signal_norm"),
        "earnings":  load_signal("earnings_signal_norm"),
    }
    signals = {k: v for k, v in signals.items() if v is not None}

    if not signals:
        print("ERROR: No signal files found. Run notebooks 05 and 06 first.")
        sys.exit(1)

    print(f"\nSignals loaded: {list(signals.keys())}")

    # Check which horizons have data
    available_horizons = []
    for h in SIGNAL_HORIZONS:
        fwd = load_fwd_returns(h)
        if fwd is not None:
            available_horizons.append(h)
        else:
            print(f"  WARNING: fwd_returns_{h}d.parquet not found -- skipping {h}d horizon.")

    if not available_horizons:
        print("ERROR: No forward return files found. Run notebook 01 first.")
        sys.exit(1)

    print(f"  Forward return horizons available: {available_horizons}")

    # Compute IC for all signal x horizon combinations
    print("\nComputing IC series...")
    all_ic = []
    results = {}

    for signal_name, sig_df in signals.items():
        results[signal_name] = {}
        for h in available_horizons:
            fwd_df = load_fwd_returns(h)
            ic_df  = compute_ic_series(sig_df, fwd_df)
            stats  = ic_summary(ic_df["ic"] if not ic_df.empty else pd.Series(dtype=float))

            results[signal_name][h] = stats
            print(f"  {signal_name:12s} {h:>2}d : "
                  f"IC={stats['mean_ic']:+.4f}  "
                  f"ICIR={stats['icir']:+.3f}  "
                  f"t={stats['t_stat']:+.2f}  "
                  f"n={stats['n_obs']}")

            # Store series for saving
            if not ic_df.empty:
                ic_df = ic_df.copy()
                ic_df["signal"]  = signal_name
                ic_df["horizon"] = h
                all_ic.append(ic_df.reset_index())

    # Save IC series
    if all_ic:
        ic_full = pd.concat(all_ic, ignore_index=True)
        out = DATA_SIGNALS / "ic_results.parquet"
        ic_full.to_parquet(out, index=False)
        print(f"\nIC series saved: {out.relative_to(ROOT)}")
    else:
        print("\nWARNING: No IC values computed. Signal and return dates may not overlap.")
        print("         This is expected with the 5-day GDELT test data.")
        print("         Run COLLECT_FULL_RANGE=True in notebook 05 for real results.")

    # Summary table
    print()
    print("=" * 60)
    print("IC SUMMARY TABLE")
    print("=" * 60)
    print(f"{'Signal':12s}  {'Horizon':>7}  {'Mean IC':>8}  {'ICIR':>7}  {'T-stat':>7}  {'N':>5}")
    print("-" * 58)
    for sig_name in results:
        for h in available_horizons:
            r = results[sig_name][h]
            print(f"{sig_name:12s}  {h:>5}d    "
                  f"{r['mean_ic']:>+8.4f}  "
                  f"{r['icir']:>+7.3f}  "
                  f"{r['t_stat']:>+7.2f}  "
                  f"{r['n_obs']:>5}")

    # Interpretation guide
    print()
    print("Interpretation thresholds:")
    print("  IC > 0.05, ICIR > 0.5  : Strong (publishable)")
    print("  IC 0.03-0.05, ICIR 0.3 : Meaningful")
    print("  IC < 0.01, ICIR < 0.1  : No signal")
    print()
    print("NOTE: With 10 tickers and sparse data, IC is very noisy.")
    print("      Low IC/ICIR is expected until full GDELT collection runs.")
    print()
    print("Next: py notebooks/08_fama_macbeth.py")
    print("=" * 60)
