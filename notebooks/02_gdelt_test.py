"""
02_gdelt_test.py
----------------
Tests the GDELT pipeline with correct column indices.

Root cause of the previous failure:
  Old code used cols 0/7/10  →  GKGRECORDID / Themes / V2Locations
  Correct indices are  1/13/15 →  DATE / Organizations / V2Tone

Run from project root:
  py notebooks/02_gdelt_test.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.collectors.gdelt import GDELTCollector

collector = GDELTCollector()

# ------------------------------------------------------------------
# DIAGNOSTIC: show all columns so we can verify layout
# ------------------------------------------------------------------
print("=" * 60)
print("DIAGNOSTIC: Raw column layout")
print("=" * 60)
print("Fetching one file to verify column indices...")
print("Expected: Col 1=DATE, Col 13=Organizations, Col 15=V2Tone")
print()

import io, zipfile, requests, pandas as pd

try:
    url = "http://data.gdeltproject.org/gdeltv2/20240601000000.gkg.csv.zip"
    r   = requests.get(url, timeout=60)
    zf  = zipfile.ZipFile(io.BytesIO(r.content))
    df_raw = pd.read_csv(
        zf.open(zf.namelist()[0]),
        sep="\t", header=None,
        on_bad_lines="skip", dtype=str, nrows=1,
    )
    print(f"Total columns in file: {len(df_raw.columns)}")
    print()
    key_cols = {1: "DATE", 13: "Organizations", 15: "V2Tone"}
    for idx, name in key_cols.items():
        val = str(df_raw.iloc[0, idx])[:100] if idx < len(df_raw.columns) else "OUT OF RANGE"
        print(f"Col {idx:02d} ({name}): {val}")
except Exception as e:
    print(f"Diagnostic fetch failed: {e}")

# ------------------------------------------------------------------
# Test 1: fetch_day with correct columns
# ------------------------------------------------------------------
print()
print("=" * 60)
print("Test 1: fetch_day")
print("=" * 60)

raw_df = collector.fetch_day("20240601")

if raw_df is None:
    print("ERROR: fetch returned None.")
    sys.exit(1)

print(f"Shape: {raw_df.shape}")
print("\nSample row (first 3 columns we read):")
print(f"  date_raw      : {str(raw_df['date_raw'].iloc[0])[:30]}")
print(f"  organizations : {str(raw_df['organizations'].iloc[0])[:100]}")
print(f"  tone_raw      : {str(raw_df['tone_raw'].iloc[0])[:100]}")

# ------------------------------------------------------------------
# Test 2: parse_day
# ------------------------------------------------------------------
print()
print("=" * 60)
print("Test 2: parse_day")
print("=" * 60)

parsed = collector.parse_day(raw_df)
print(f"Records parsed: {len(parsed)}")

if parsed.empty:
    # This is OK — not every day has our 10 tickers
    # Let's check what companies ARE in the file
    print()
    print("No ticker matches. Checking what organizations appear in raw data...")
    sample_orgs = raw_df["organizations"].dropna().head(20)
    for i, org in enumerate(sample_orgs):
        print(f"  Row {i}: {str(org)[:120]}")
    print()
    print("If none of these match our COMPANY_MAP, try an earnings date.")
    print("e.g. AAPL earnings: 2024-02-01, MSFT earnings: 2024-01-31")
else:
    print(f"Tickers found : {sorted(parsed['ticker'].unique())}")
    print(f"Tone range    : {parsed['tone'].min():.2f} to {parsed['tone'].max():.2f}")
    print()
    print(parsed.head(10).to_string(index=False))

# ------------------------------------------------------------------
# Test 3: try an earnings date (much more likely to have coverage)
# ------------------------------------------------------------------
print()
print("=" * 60)
print("Test 3: earnings date — AAPL Q4 2023 (2024-02-01)")
print("=" * 60)

raw_earnings = collector.fetch_day("20240201")
parsed_earnings = collector.parse_day(raw_earnings)

print(f"Records: {len(parsed_earnings)}")
if not parsed_earnings.empty:
    print(f"Tickers: {sorted(parsed_earnings['ticker'].unique())}")
    print(parsed_earnings.groupby("ticker")["tone"].agg(["count", "mean"]).round(3))

# ------------------------------------------------------------------
# Test 4: collect a 5-day range around NVDA earnings (2024-02-21)
# ------------------------------------------------------------------
print()
print("=" * 60)
print("Test 4: collect_range — 5 days around NVDA earnings")
print("=" * 60)

out_path = ROOT / "data" / "raw" / "gdelt"
out_path.mkdir(parents=True, exist_ok=True)

records = collector.collect_range(
    start_date = "2024-02-19",
    end_date   = "2024-02-23",
    output_path = out_path,
)

print(f"\nTotal records: {len(records)}")

if not records.empty:
    print(records.groupby("ticker")["tone"].agg(["count", "mean"]).round(3))

    wide = GDELTCollector.aggregate_daily(records)
    print(f"\nWide signal shape: {wide.shape}")
    print(wide.round(2))

    records.to_parquet(out_path / "gdelt_raw.parquet", index=False)
    wide.to_parquet(out_path / "gdelt_signal.parquet")
    print("\nSaved:")
    print("  data/raw/gdelt/gdelt_raw.parquet")
    print("  data/raw/gdelt/gdelt_signal.parquet")
else:
    print("Still 0 records — see organization samples above.")
    print("The company name matching may need adjustment for your ticker set.")

print()
print("=" * 60)
print("All tests complete.")
print("=" * 60)
