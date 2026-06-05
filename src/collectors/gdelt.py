"""
GDELT GKG v2.1 Collector
------------------------
Fetches GDELT Global Knowledge Graph data and extracts
company sentiment signals.

COLUMN LAYOUT (GKG v2.1 — 27 columns, tab-separated):
  Col  1 → DATE           (YYYYMMDDHHMMSS)
  Col 13 → Organizations  (semicolon-separated company names)
  Col 15 → V2Tone         (comma-separated: tone, pos, neg, polarity, ...)

Common mistake: earlier versions of this file used cols 0/7/10
which are GKGRECORDID, Themes (policy tags), and V2Locations.
Those are wrong. The correct indices are 1/13/15.

Reference:
  GDELT GKG 2.1 Codebook
  http://data.gdeltproject.org/documentation/
  GDELT-Global_Knowledge_Graph_Codebook-V2.1.pdf
"""

import io
import time
import zipfile
from datetime import datetime, timedelta

import pandas as pd
import requests


# ---------------------------------------------------------------------------
# Company → ticker mapping
# Matching is case-insensitive substring on the Organizations field.
# ---------------------------------------------------------------------------
COMPANY_MAP = {
    "AAPL":  ["Apple Inc", "Apple Computer", "Apple Corp"],
    "MSFT":  ["Microsoft Corporation", "Microsoft Corp"],
    "GOOGL": ["Alphabet Inc", "Google LLC", "Google Inc"],
    "AMZN":  ["Amazon.com", "Amazon Inc", "Amazon Web Services"],
    "NVDA":  ["NVIDIA Corporation", "Nvidia Corp", "NVIDIA"],
    "META":  ["Meta Platforms", "Facebook Inc", "Facebook"],
    "TSLA":  ["Tesla Inc", "Tesla Motors"],
    "NFLX":  ["Netflix Inc", "Netflix"],
    "JPM":   ["JPMorgan Chase", "JP Morgan", "JPMorgan"],
    "GS":    ["Goldman Sachs", "Goldman Sachs Group"],
}

# Correct GKG v2.1 column indices
COL_DATE  =  1   # DATE (YYYYMMDDHHMMSS)
COL_ORGS  = 13   # Organizations (company names)
COL_TONE  = 15   # V2Tone (comma-separated tone values)


class GDELTCollector:
    BASE_URL = "http://data.gdeltproject.org/gdeltv2/"

    def __init__(self, company_map: dict = None, sleep_sec: float = 0.4):
        self.company_map = company_map or COMPANY_MAP
        self.sleep_sec   = sleep_sec

    # ------------------------------------------------------------------
    # Layer 1: raw fetch
    # ------------------------------------------------------------------
    def fetch_day(self, date_str: str) -> pd.DataFrame | None:
        """
        Download raw GKG CSV for one date (YYYYMMDD).
        Only reads the three columns we need — saves memory.
        Returns None on failure.
        """
        url = f"{self.BASE_URL}{date_str}000000.gkg.csv.zip"
        try:
            response = requests.get(url, timeout=60)
            if response.status_code != 200:
                print(f"  [GDELT] HTTP {response.status_code} for {date_str}")
                return None

            zf       = zipfile.ZipFile(io.BytesIO(response.content))
            filename = zf.namelist()[0]

            df = pd.read_csv(
                zf.open(filename),
                sep      = "\t",
                header   = None,
                usecols  = [COL_DATE, COL_ORGS, COL_TONE],
                names    = ["date_raw", "organizations", "tone_raw"],
                on_bad_lines = "skip",
                dtype    = str,
            )
            return df

        except Exception as e:
            print(f"  [GDELT] Error fetching {date_str}: {e}")
            return None

    # ------------------------------------------------------------------
    # Layer 2: parse into clean (date, ticker, tone) records
    # ------------------------------------------------------------------
    def parse_day(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Parse raw GKG DataFrame → clean (date, ticker, tone) records.

        Steps:
          1. Parse date from col 1  (YYYYMMDDHHMMSS → date only)
          2. Parse tone from col 15 (first value of comma-separated string)
          3. Match col 13 (Organizations) against COMPANY_MAP
          4. Return one row per (date, ticker) mention
        """
        if raw_df is None or raw_df.empty:
            return pd.DataFrame(columns=["date", "ticker", "tone"])

        out = []

        for _, row in raw_df.iterrows():
            # 1. Parse date (first 8 chars of YYYYMMDDHHMMSS)
            try:
                date = datetime.strptime(
                    str(row["date_raw"])[:8], "%Y%m%d"
                ).date()
            except Exception:
                continue

            # 2. Parse tone — V2Tone format:
            #    "tone,pos_score,neg_score,polarity,arf_pos,arf_neg,word_count"
            #    We want the first value (overall tone, range -100 to +100)
            try:
                tone = float(str(row["tone_raw"]).split(",")[0])
            except Exception:
                continue

            # 3. Match company name in Organizations field
            org_text = str(row["organizations"]).lower()
            ticker   = self._match_ticker(org_text)
            if ticker is None:
                continue

            out.append({
                "date":   date,
                "ticker": ticker,
                "tone":   tone,
            })

        return pd.DataFrame(out)

    def _match_ticker(self, org_text_lower: str) -> str | None:
        """Return first matching ticker for an org field, or None."""
        for ticker, keywords in self.company_map.items():
            if any(kw.lower() in org_text_lower for kw in keywords):
                return ticker
        return None

    # ------------------------------------------------------------------
    # Layer 3: collect a date range with checkpointing
    # ------------------------------------------------------------------
    def collect_range(
        self,
        start_date:  str,
        end_date:    str,
        output_path = None,
    ) -> pd.DataFrame:
        """
        Collect and parse GDELT data for [start_date, end_date].

        Parameters
        ----------
        start_date, end_date : str  (YYYY-MM-DD)
        output_path : Path, optional
            Save daily parquet chunks here as checkpoints.
            Useful for long ranges — progress is not lost on failure.

        Returns
        -------
        pd.DataFrame with columns: date, ticker, tone
        """
        start      = datetime.strptime(start_date, "%Y-%m-%d")
        end        = datetime.strptime(end_date,   "%Y-%m-%d")
        all_frames = []
        current    = start
        total_days = (end - start).days + 1
        day_num    = 0

        while current <= end:
            day_num  += 1
            date_str  = current.strftime("%Y%m%d")
            print(f"  [{day_num}/{total_days}] {date_str} ...", end=" ", flush=True)

            raw    = self.fetch_day(date_str)
            parsed = self.parse_day(raw)

            if parsed.empty:
                print("0 records")
            else:
                print(f"{len(parsed)} records  "
                      f"tickers={sorted(parsed['ticker'].unique())}")
                all_frames.append(parsed)

                if output_path is not None:
                    chunk_path = output_path / f"gdelt_{date_str}.parquet"
                    parsed.to_parquet(chunk_path, index=False)

            current += timedelta(days=1)
            time.sleep(self.sleep_sec)

        if not all_frames:
            print("[GDELT] Warning: no records collected.")
            return pd.DataFrame(columns=["date", "ticker", "tone"])

        combined = pd.concat(all_frames, ignore_index=True)
        combined["date"] = pd.to_datetime(combined["date"])
        return combined

    # ------------------------------------------------------------------
    # Layer 4: aggregate to wide daily signal
    # ------------------------------------------------------------------
    @staticmethod
    def aggregate_daily(raw_records: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate (date, ticker, tone) → wide DataFrame.

        Returns
        -------
        DataFrame: index=date, columns=tickers, values=mean tone score.
        """
        if raw_records.empty:
            return pd.DataFrame()

        daily = (
            raw_records
            .groupby(["date", "ticker"])["tone"]
            .agg(mean_tone="mean", n_articles="count")
            .reset_index()
        )

        wide = daily.pivot(
            index="date", columns="ticker", values="mean_tone"
        )
        wide.index = pd.to_datetime(wide.index)
        wide = wide.sort_index()
        wide.columns.name = None
        return wide

    # ------------------------------------------------------------------
    # Diagnostic: inspect raw columns (call this if parsing breaks)
    # ------------------------------------------------------------------
    def inspect_columns(self, date_str: str = "20240601"):
        """
        Print all columns of a raw GKG file.
        Use this to verify column indices if GDELT changes their format.
        """
        url = f"{self.BASE_URL}{date_str}000000.gkg.csv.zip"
        response = requests.get(url, timeout=60)
        zf = zipfile.ZipFile(io.BytesIO(response.content))
        df = pd.read_csv(
            zf.open(zf.namelist()[0]),
            sep="\t", header=None,
            on_bad_lines="skip", dtype=str, nrows=2,
        )
        print(f"Total columns: {len(df.columns)}")
        print()
        for i in range(len(df.columns)):
            val = str(df.iloc[0, i])[:100]
            print(f"Col {i:02d}: {val}")
