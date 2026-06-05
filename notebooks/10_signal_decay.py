"""
10_signal_decay.py
------------------
Measure how quickly the signal's IC decays as the holding period lengthens.

IC is computed at horizons [1, 2, 3, 5, 7, 10, 15, 21, 42, 63] days.
An exponential decay is fitted to find the signal half-life.

Implications for portfolio construction:
  half-life < 7d  -> rebalance daily or weekly
  half-life 7-21d -> weekly rebalance optimal
  half-life > 21d -> monthly rebalance may suffice

Also generates fwd_returns_10d.parquet if it is missing from notebook 01.

Inputs:
  data/signals/composite_signal.parquet
  data/raw/prices/stock_prices.parquet

Outputs:
  data/signals/decay_results.parquet      -- IC by horizon
  data/raw/prices/fwd_returns_10d.parquet -- created if missing
  Prints decay table and half-life estimate.

Run:
  py notebooks/10_signal_decay.py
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

HORIZONS    = [1, 2, 3, 5, 7, 10, 15, 21, 42, 63]
MIN_TICKERS = 4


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


def make_fwd(prices, h):
    return prices.pct_change(h).shift(-h)


def compute_ic_array(signal_df, fwd_df):
    common = signal_df.index.intersection(fwd_df.index)
    ics = []
    for date in common:
        s = signal_df.loc[date].dropna()
        r = fwd_df.loc[date].dropna()
        both = s.index.intersection(r.index)
        if len(both) < MIN_TICKERS:
            continue
        ic, _ = spearmanr(s[both], r[both])
        if np.isfinite(ic):
            ics.append(ic)
    return np.array(ics)


# ---------------------------------------------------------------------------
# Exponential decay fit
# ---------------------------------------------------------------------------
def fit_half_life(horizons, ic_values):
    """
    Fit IC(h) = a * exp(-b * h) and return half-life = ln(2) / b.
    Returns nan if fit fails or is physically meaningless.
    """
    try:
        from scipy.optimize import curve_fit

        def exp_decay(x, a, b):
            return a * np.exp(-b * x)

        x = np.array(horizons, dtype=float)
        y = np.array(ic_values, dtype=float)

        finite = np.isfinite(y)
        if finite.sum() < 4:
            return np.nan

        x, y = x[finite], y[finite]

        if y.mean() <= 0:
            return np.nan

        popt, _ = curve_fit(exp_decay, x, y, p0=[y[0], 0.05], maxfev=5000)
        a, b = popt
        if b <= 0 or a <= 0:
            return np.nan
        return np.log(2) / b

    except Exception:
        return np.nan


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("AlphaLens -- Signal Decay Analysis")
    print("=" * 60)

    signal = load_signal("composite_signal")
    prices = load_prices()

    if signal is None:
        print("ERROR: composite_signal.parquet not found. Run notebook 06 first.")
        sys.exit(1)

    # Generate 10D fwd returns if missing
    fwd_10d_path = DATA_RAW / "prices" / "fwd_returns_10d.parquet"
    if not fwd_10d_path.exists():
        print("\nGenerating fwd_returns_10d.parquet (missing from notebook 01)...")
        make_fwd(prices, 10).to_parquet(fwd_10d_path)
        print(f"  Saved: {fwd_10d_path.relative_to(ROOT)}")

    # Compute IC at all decay horizons
    print("\nComputing IC at each horizon...")
    rows = []

    for h in HORIZONS:
        fwd  = make_fwd(prices, h)
        ics  = compute_ic_array(signal, fwd)
        n    = len(ics)

        if n == 0:
            mean_ic = np.nan
            icir    = np.nan
        else:
            mean_ic = ics.mean()
            std_ic  = ics.std()
            icir    = mean_ic / std_ic if std_ic > 0 else np.nan

        rows.append({"horizon": h, "mean_ic": mean_ic, "icir": icir, "n_obs": n})

        ic_str   = f"{mean_ic:>+8.4f}" if np.isfinite(mean_ic) else "     nan"
        icir_str = f"{icir:>+7.4f}"    if np.isfinite(icir)    else "    nan"
        print(f"  {h:>3}d:  IC={ic_str}  ICIR={icir_str}  n={n}")

    decay_df = pd.DataFrame(rows)

    # Save decay results
    out = DATA_SIGNALS / "decay_results.parquet"
    decay_df.to_parquet(out, index=False)
    print(f"\nDecay results saved: {out.relative_to(ROOT)}")

    # Fit half-life
    valid = decay_df.dropna(subset=["mean_ic"])
    half_life = fit_half_life(valid["horizon"].tolist(), valid["mean_ic"].tolist())

    # Summary table
    print()
    print("=" * 60)
    print("SIGNAL DECAY TABLE  (composite signal)")
    print("=" * 60)
    print(f"{'Horizon':>8}  {'Mean IC':>8}  {'ICIR':>8}  {'N obs':>6}")
    print("-" * 38)
    for _, row in decay_df.iterrows():
        ic_s   = f"{row['mean_ic']:>+8.4f}" if np.isfinite(row["mean_ic"]) else "     nan"
        icir_s = f"{row['icir']:>+8.4f}"    if np.isfinite(row["icir"])    else "     nan"
        print(f"{int(row['horizon']):>6}d    {ic_s}  {icir_s}  {int(row['n_obs']):>6}")

    print()
    if np.isfinite(half_life):
        print(f"Signal half-life (exponential fit): {half_life:.1f} trading days")
        if half_life < 7:
            print("  -> Rapid decay: rebalance daily or weekly.")
        elif half_life < 21:
            print("  -> Medium decay: weekly rebalance is near-optimal.")
        else:
            print("  -> Slow decay: monthly rebalance acceptable.")
    else:
        print("Half-life: not determinable with current sparse data.")
        print("Run full GDELT collection for a reliable estimate.")

    print()
    print("NOTE: IC at long horizons (42d, 63d) will be NaN with 5-day GDELT test data.")
    print("      These are only meaningful with the full 2020-2024 date range.")
    print()
    print("Next: py notebooks/11_factor_tearsheet.py")
    print("=" * 60)
