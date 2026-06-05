"""
03_earnings_transcripts.py
--------------------------
Collects earnings call text using three sources in order of preference.

SOURCE PRIORITY:
  Option A  →  SEC EDGAR 8-K filings        (best — official, free, rich text)
  Option B  →  financebench HuggingFace     (already downloaded, 150 rows)
  Option C  →  Synthetic sample             (always works, for pipeline testing)

SETUP REQUIRED FOR OPTION A:
  pip install sec-edgar-downloader

Run from project root:
  py notebooks/03_earnings_transcripts.py
"""

import sys
import re
import time
from pathlib import Path

import pandas as pd

ROOT      = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "earnings"
DATA_PATH.mkdir(parents=True, exist_ok=True)

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN",
    "NVDA", "META", "TSLA", "NFLX", "JPM", "GS",
]

# ---------------------------------------------------------------------------
# Option A: SEC EDGAR 8-K filings
# Best source — official quarterly earnings press releases.
# Install with: pip install sec-edgar-downloader
# ---------------------------------------------------------------------------
def try_sec_edgar(tickers=None, filings_per_ticker=10):
    """
    Downloads 8-K filings (earnings press releases) from SEC EDGAR.
    Parses text from each filing and saves to parquet.
    """
    print("\n[Option A] SEC EDGAR 8-K filings")
    print("  Install required: pip install sec-edgar-downloader")
    print("  (already installed? this will proceed automatically)")

    try:
        from sec_edgar_downloader import Downloader

        sec_raw_path = DATA_PATH / "sec_raw"
        sec_raw_path.mkdir(parents=True, exist_ok=True)

        dl = Downloader(
            "AlphaLens Research",
            "research@alphalens.com",
            str(sec_raw_path),
        )

        tickers = tickers or TICKERS
        print(f"\n  Downloading {filings_per_ticker} 8-K filings per ticker...")

        for ticker in tickers:
            print(f"  {ticker} ...", end=" ")
            try:
                dl.get("8-K", ticker, limit=filings_per_ticker)
                print("ok")
            except Exception as e:
                print(f"failed: {e}")
            time.sleep(0.3)

        # Parse downloaded filings
        print("\n  Parsing downloaded filings...")
        records = []

        for ticker_path in sec_raw_path.glob("*/8-K/*"):
            ticker = ticker_path.parts[-3]  # folder name = ticker
            for filing_dir in sorted(ticker_path.iterdir()):
                if not filing_dir.is_dir():
                    continue
                # Find the primary document
                for txt_file in filing_dir.glob("*.txt"):
                    try:
                        raw_text = txt_file.read_text(
                            encoding="utf-8", errors="ignore"
                        )
                        # Strip SGML/HTML tags for cleaner FinBERT input
                        clean_text = re.sub(r"<[^>]+>", " ", raw_text)
                        clean_text = re.sub(r"\s+", " ", clean_text).strip()

                        # Filing date from folder name (YYYY-MM-DD)
                        filing_date = pd.to_datetime(
                            filing_dir.name[:10], errors="coerce"
                        )

                        records.append({
                            "ticker":  ticker,
                            "date":    filing_date,
                            "source":  "sec_8k",
                            # First 2000 chars is usually the earnings summary
                            "text":    clean_text[:2000],
                            "file":    str(txt_file.name),
                        })
                        break  # one file per filing directory
                    except Exception:
                        continue

        if records:
            df = pd.DataFrame(records).sort_values(["ticker", "date"])
            df = df.dropna(subset=["date", "text"])
            df = df[df["text"].str.len() > 100]   # drop near-empty filings

            path = DATA_PATH / "earnings_sec_8k.parquet"
            df.to_parquet(path, index=False)
            print(f"\n  Saved {len(df)} filings → {path.name}")
            print(f"  Tickers covered: {sorted(df['ticker'].unique())}")
            return df
        else:
            print("  No filings parsed. Check data/raw/earnings/sec_raw/")
            return None

    except ImportError:
        print()
        print("  sec-edgar-downloader not installed.")
        print("  Run this command, then re-run this script:")
        print()
        print("      pip install sec-edgar-downloader")
        print()
        return None

    except Exception as e:
        print(f"  Unexpected error: {e}")
        return None


# ---------------------------------------------------------------------------
# Option B: financebench (already on disk from previous run)
# 150 rows of financial QA from 10-K filings.
# Good enough for testing — not earnings-specific but covers FinBERT pipeline.
# ---------------------------------------------------------------------------
def try_financebench():
    """
    Use the financebench dataset already downloaded.
    Extract the 'evidence' text field for FinBERT scoring.
    """
    print("\n[Option B] financebench (already downloaded)")

    path = DATA_PATH / "earnings_financebench.parquet"
    if not path.exists():
        print("  Not found on disk.")
        return None

    try:
        df = pd.read_parquet(path)
        print(f"  Loaded {len(df)} rows")

        # Extract text from 'evidence' field (list of dicts with 'evidence_text')
        def extract_evidence_text(ev):
            try:
                if isinstance(ev, list):
                    return " ".join(
                        item.get("evidence_text", "") for item in ev
                    )
                return str(ev)[:1000]
            except Exception:
                return ""

        df["text"] = df["evidence"].apply(extract_evidence_text)
        df["text"] = df["text"].str[:2000]

        # Add required columns
        df["ticker"] = df["company"].str.upper().str[:4]   # crude approximation
        df["source"] = "financebench"
        df["date"]   = pd.to_datetime(
            df["doc_period"].astype(str) + "-01-01", errors="coerce"
        )

        # Keep only rows with usable text
        df = df[df["text"].str.len() > 50][
            ["ticker", "date", "source", "text"]
        ]

        path_out = DATA_PATH / "earnings_financebench_parsed.parquet"
        df.to_parquet(path_out, index=False)
        print(f"  Saved {len(df)} usable rows → {path_out.name}")
        return df

    except Exception as e:
        print(f"  Failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Option C: Synthetic sample — always works, for pipeline testing
# ---------------------------------------------------------------------------
def create_synthetic():
    """
    12 realistic earnings text samples — one positive and one negative
    quarter per ticker. Lets you run and verify FinBERT immediately.
    """
    print("\n[Option C] Creating synthetic test sample...")

    SAMPLES = [
        # AAPL
        {"ticker": "AAPL", "quarter": "Q4 2024", "tone": "positive",
         "text": "Apple reported record quarterly revenue of 124.3 billion dollars, up 6 percent year over year. iPhone revenue exceeded expectations driven by strong upgrade cycles in emerging markets. Services revenue reached an all-time high. CEO Tim Cook highlighted the strength of the installed base and confidence in the AI product roadmap."},
        {"ticker": "AAPL", "quarter": "Q2 2024", "tone": "negative",
         "text": "Revenue of 90.8 billion dollars came in below analyst expectations amid persistent weakness in Greater China. iPhone unit volumes declined 10 percent. Management guided cautiously for the upcoming quarter citing macroeconomic headwinds and competitive pressure in the premium smartphone segment."},
        # MSFT
        {"ticker": "MSFT", "quarter": "Q4 2024", "tone": "positive",
         "text": "Microsoft Azure grew 29 percent year over year, ahead of the 26 percent consensus estimate. Copilot commercial seats exceeded 400 million. Operating margins expanded to 45 percent. Management raised full-year guidance citing accelerating enterprise AI adoption and strong renewal rates across Office 365."},
        {"ticker": "MSFT", "quarter": "Q1 2024", "tone": "negative",
         "text": "Cloud growth decelerated to 22 percent as enterprise optimization headwinds intensified. Several large Azure contracts were delayed into subsequent quarters. PC market weakness weighed on Windows OEM revenue. Margins compressed on increased capital expenditure for AI infrastructure build-out."},
        # NVDA
        {"ticker": "NVDA", "quarter": "Q3 2024", "tone": "positive",
         "text": "NVIDIA data center revenue reached 14.5 billion dollars, tripling year over year. Gross margins expanded to 74.6 percent. Demand for H100 and H200 processors significantly exceeded supply. CEO Jensen Huang described the current AI infrastructure buildout as a fundamental platform shift comparable to the transition to mobile computing."},
        {"ticker": "NVDA", "quarter": "Q4 2023", "tone": "negative",
         "text": "Gaming revenue declined 46 percent amid channel inventory normalization following the crypto mining downturn. Data center growth slowed on export restrictions to China. Management acknowledged elevated competitive pressure from AMD in the inference market and guided conservatively for the coming quarter."},
        # TSLA
        {"ticker": "TSLA", "quarter": "Q3 2024", "tone": "negative",
         "text": "Tesla deliveries of 435,000 vehicles fell short of the 470,000 consensus estimate. Automotive gross margin declined to 17.1 percent as aggressive pricing actions continued. Free cash flow turned negative. Management maintained its full-year volume target but acknowledged that the path to margin recovery depends heavily on the production ramp of the next-generation vehicle platform."},
        {"ticker": "TSLA", "quarter": "Q2 2023", "tone": "positive",
         "text": "Record quarterly deliveries of 466,140 vehicles exceeded expectations. Energy storage deployments reached 3.7 gigawatt-hours, a quarterly record. Despite margin pressure from price reductions, management expressed confidence that volume growth and cost reduction from the 4680 cell ramp would restore profitability by year-end."},
        # AMZN
        {"ticker": "AMZN", "quarter": "Q4 2024", "tone": "positive",
         "text": "Amazon Web Services revenue grew 19 percent as cloud optimization headwinds abated ahead of schedule. Advertising revenue increased 27 percent driven by sponsored products and Prime Video. North America retail operating income reached 5.6 billion dollars. First quarter guidance of 151 to 155.5 billion dollars was materially above the 148.6 billion dollar consensus."},
        # GOOGL
        {"ticker": "GOOGL", "quarter": "Q3 2024", "tone": "positive",
         "text": "Alphabet reported search revenue growth of 12.3 percent, reflecting both AI-enhanced results and a recovery in advertiser spending. Google Cloud revenue grew 28 percent and reached operating profitability. YouTube advertising revenue increased 12 percent. Management highlighted progress in Gemini model deployment across consumer and enterprise products."},
        # JPM
        {"ticker": "JPM", "quarter": "Q4 2024", "tone": "positive",
         "text": "JPMorgan Chase reported net income of 12.9 billion dollars, driven by resilient net interest income and a 46 percent surge in investment banking fees on recovering M&A activity. Credit quality remained broadly stable. Management noted that the consumer balance sheet is healthy and expressed measured optimism about the economic outlook for 2025."},
        # GS
        {"ticker": "GS", "quarter": "Q3 2024", "tone": "negative",
         "text": "Goldman Sachs FICC revenues declined 12 percent on reduced rates volatility and lower client activity. The ongoing wind-down of the consumer banking segment generated additional restructuring charges. Asset and wealth management flows were mixed. Management acknowledged that the return on equity target of 15 to 17 percent remains challenging in the current environment."},
    ]

    df = pd.DataFrame(SAMPLES)
    df["date"]   = pd.to_datetime("2024-01-01")
    df["source"] = "synthetic"
    df = df[["ticker", "date", "source", "text"]]

    path = DATA_PATH / "earnings_synthetic.parquet"
    df.to_parquet(path, index=False)
    print(f"  Saved {len(df)} synthetic samples → {path.name}")
    print()
    print("  These are realistic enough for FinBERT testing.")
    print("  Replace with real SEC 8-K data for IC / Fama-MacBeth analysis.")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("AlphaLens — Earnings Transcript Collection")
    print("=" * 60)

    collected = []

    # Option A — SEC EDGAR (best source)
    df_a = try_sec_edgar(filings_per_ticker=10)
    if df_a is not None and not df_a.empty:
        collected.append(("sec_8k", df_a))

    # Option B — financebench (already downloaded)
    df_b = try_financebench()
    if df_b is not None and not df_b.empty:
        collected.append(("financebench", df_b))

    # Option C — synthetic (always succeeds)
    df_c = create_synthetic()
    collected.append(("synthetic", df_c))

    # Summary
    print()
    print("=" * 60)
    print("COLLECTION SUMMARY")
    print("=" * 60)
    for name, df in collected:
        has_real = "✓ real text" if name != "synthetic" else "⚠ synthetic"
        print(f"  {name:20s}: {len(df):>4} rows  {has_real}")

    print()
    if any(n == "sec_8k" for n, _ in collected):
        print("STATUS: Real earnings data available. Ready for full pipeline.")
        print("Next  : py notebooks/04_finbert_scoring.py")
    else:
        print("STATUS: sec-edgar-downloader not installed.")
        print()
        print("  Run: pip install sec-edgar-downloader")
        print("  Then re-run this script to download real 8-K filings.")
        print()
        print("  For now: synthetic data lets you test the full FinBERT")
        print("  pipeline end-to-end. IC and Fama-MacBeth need real data.")
        print()
        print("Next: py notebooks/04_finbert_scoring.py")
        print("      (will run on synthetic data — good for pipeline testing)")
