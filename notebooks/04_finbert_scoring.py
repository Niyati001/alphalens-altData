"""
04_finbert_scoring.py
---------------------
Runs FinBERT sentiment scoring on all available earnings text.

FinBERT is a BERT model fine-tuned on ~10,000 financial sentences.
It outputs three labels: positive / negative / neutral.
We convert these to a numeric score in [-1, +1].

Input files (uses whichever exist, in priority order):
  data/raw/earnings/earnings_sec_8k.parquet        ← real data (best)
  data/raw/earnings/earnings_financebench_parsed.parquet
  data/raw/earnings/earnings_synthetic.parquet     ← always exists

Output:
  data/processed/earnings_sentiment.parquet
  Columns: ticker, date, source, text, sentiment_label,
           sentiment_score, positive_prob, negative_prob, neutral_prob

Install:
  pip install transformers torch

Run:
  py notebooks/04_finbert_scoring.py
"""

import sys
import warnings
from pathlib import Path

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

ROOT           = Path(__file__).resolve().parent.parent
EARNINGS_PATH  = ROOT / "data" / "raw" / "earnings"
PROCESSED_PATH = ROOT / "data" / "processed"
PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

# Numeric mapping: positive=+1 scaled by confidence, negative=-1 scaled, neutral=0
LABEL_SIGN = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}


# ---------------------------------------------------------------------------
# Step 1: Load earnings data
# ---------------------------------------------------------------------------
def load_earnings() -> pd.DataFrame:
    """Load best available earnings data."""

    sources = [
        ("sec_8k",       EARNINGS_PATH / "earnings_sec_8k.parquet"),
        ("financebench", EARNINGS_PATH / "earnings_financebench_parsed.parquet"),
        ("synthetic",    EARNINGS_PATH / "earnings_synthetic.parquet"),
    ]

    frames = []
    for name, path in sources:
        if path.exists():
            df = pd.read_parquet(path)
            # Ensure required columns exist
            if "text" in df.columns and "ticker" in df.columns:
                df["_source_file"] = name
                frames.append(df)
                print(f"  Loaded {len(df):>4} rows from {name}")

    if not frames:
        print("ERROR: No earnings data found.")
        print("Run notebooks/03_earnings_transcripts.py first.")
        sys.exit(1)

    combined = pd.concat(frames, ignore_index=True)

    # Deduplicate: if real data exists, drop synthetic for same ticker+date
    if len(frames) > 1:
        combined = combined.sort_values(
            "_source_file",
            key=lambda s: s.map({"sec_8k": 0, "financebench": 1, "synthetic": 2})
        ).drop_duplicates(subset=["ticker", "date"], keep="first")

    combined = combined.dropna(subset=["text"])
    combined = combined[combined["text"].str.len() > 50]
    combined = combined.reset_index(drop=True)

    print(f"\n  Total: {len(combined)} rows across {combined['ticker'].nunique()} tickers")
    return combined


# ---------------------------------------------------------------------------
# Step 2: Load FinBERT
# ---------------------------------------------------------------------------
def load_finbert():
    """Load ProsusAI/finbert from HuggingFace."""
    print("\nLoading FinBERT model...")
    print("  Model: ProsusAI/finbert (~440 MB, downloads once)")

    try:
        from transformers import pipeline
        import torch

        device = 0 if torch.cuda.is_available() else -1
        device_name = "GPU" if device == 0 else "CPU"
        print(f"  Device: {device_name}")

        # pipeline handles tokenisation + inference in one call
        finbert = pipeline(
            task            = "text-classification",
            model           = "ProsusAI/finbert",
            tokenizer       = "ProsusAI/finbert",
            device          = device,
            top_k           = None,     # return all three label scores
            truncation      = True,
            max_length      = 512,
        )
        print("  FinBERT loaded successfully.")
        return finbert

    except ImportError:
        print("ERROR: transformers or torch not installed.")
        print("Run: pip install transformers torch")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Step 3: Score in batches
# ---------------------------------------------------------------------------
def score_texts(finbert, texts: list[str], batch_size: int = 16) -> list[dict]:
    """
    Score a list of texts with FinBERT.

    Returns list of dicts:
      {sentiment_label, sentiment_score, positive_prob, negative_prob, neutral_prob}
    """
    results = []
    total   = len(texts)

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]

        # Truncate each text to avoid tokenizer warnings
        batch = [str(t)[:1800] for t in batch]

        try:
            raw_outputs = finbert(batch)
        except Exception as e:
            print(f"  Batch {i}–{i+batch_size} failed: {e}")
            # Fill with neutral on failure
            for _ in batch:
                results.append({
                    "sentiment_label": "neutral",
                    "sentiment_score": 0.0,
                    "positive_prob":   0.333,
                    "negative_prob":   0.333,
                    "neutral_prob":    0.334,
                })
            continue

        for output in raw_outputs:
            # output is a list of {label, score} dicts — one per class
            probs = {item["label"]: item["score"] for item in output}

            pos   = probs.get("positive", 0.0)
            neg   = probs.get("negative", 0.0)
            neu   = probs.get("neutral",  0.0)

            # Dominant label
            label = max(probs, key=probs.get)

            # Numeric score: signed probability difference
            # Range: -1 (fully negative) to +1 (fully positive)
            score = pos - neg

            results.append({
                "sentiment_label": label,
                "sentiment_score": round(score, 6),
                "positive_prob":   round(pos, 6),
                "negative_prob":   round(neg, 6),
                "neutral_prob":    round(neu, 6),
            })

        # Progress
        done = min(i + batch_size, total)
        pct  = done / total * 100
        print(f"  Scored {done:>4}/{total}  ({pct:.0f}%)", end="\r")

    print()  # newline after progress
    return results


# ---------------------------------------------------------------------------
# Step 4: Aggregate to daily signal per ticker
# ---------------------------------------------------------------------------
def aggregate_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate multiple documents per (ticker, date) into a single
    daily sentiment score.

    Uses mean sentiment_score, weighted by text length as a proxy
    for document importance.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["weight"] = df["text"].str.len().clip(upper=2000)

    def weighted_mean(g):
        return np.average(g["sentiment_score"], weights=g["weight"])

    daily = (
        df.groupby(["date", "ticker"])
        .apply(weighted_mean, include_groups=False)
        .reset_index(name="earnings_sentiment")
    )

    # Also compute dominant label and n_docs
    label_counts = (
        df.groupby(["date", "ticker"])["sentiment_label"]
        .agg(lambda x: x.mode().iloc[0])
        .reset_index()
        .rename(columns={"sentiment_label": "dominant_label"})
    )

    n_docs = (
        df.groupby(["date", "ticker"])
        .size()
        .reset_index(name="n_docs")
    )

    daily = daily.merge(label_counts, on=["date", "ticker"])
    daily = daily.merge(n_docs,       on=["date", "ticker"])
    daily = daily.sort_values(["ticker", "date"]).reset_index(drop=True)

    return daily


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("AlphaLens — FinBERT Scoring")
    print("=" * 60)

    # 1. Load data
    print("\nStep 1: Loading earnings data...")
    earnings_df = load_earnings()

    # 2. Load model
    finbert = load_finbert()

    # 3. Score
    print(f"\nStep 2: Scoring {len(earnings_df)} documents...")
    scores = score_texts(finbert, earnings_df["text"].tolist(), batch_size=16)

    # Attach scores to DataFrame
    scores_df = pd.DataFrame(scores)
    result_df = pd.concat(
        [earnings_df.reset_index(drop=True), scores_df],
        axis=1
    )

    # Save full scored output
    full_out = PROCESSED_PATH / "earnings_scored.parquet"
    result_df.to_parquet(full_out, index=False)
    print(f"\nFull scored output → {full_out.name}")

    # 4. Aggregate to daily signal
    print("\nStep 3: Aggregating to daily signal per ticker...")
    daily_df = aggregate_to_daily(result_df)

    daily_out = PROCESSED_PATH / "earnings_sentiment_daily.parquet"
    daily_df.to_parquet(daily_out, index=False)
    print(f"Daily signal      → {daily_out.name}")

    # 5. Summary
    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)

    label_dist = result_df["sentiment_label"].value_counts()
    print("\nSentiment distribution:")
    for label, count in label_dist.items():
        pct = count / len(result_df) * 100
        bar = "█" * int(pct / 3)
        print(f"  {label:10s}: {count:>4}  ({pct:5.1f}%)  {bar}")

    print("\nMean sentiment score by ticker:")
    ticker_summary = (
        result_df.groupby("ticker")["sentiment_score"]
        .agg(["mean", "std", "count"])
        .round(3)
        .sort_values("mean", ascending=False)
    )
    print(ticker_summary.to_string())

    print()
    print(f"Saved {len(daily_df)} daily (ticker, date) records")
    print()
    print("=" * 60)
    print("Next: py notebooks/05_gdelt_signal.py")
    print("      (builds daily GDELT tone signal + normalisation)")
    print("=" * 60)
