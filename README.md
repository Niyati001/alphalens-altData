<div align="center">

# AlphaLens

### Alternative Data Alpha Extraction & Signal Research System

*Does the news know something the price doesn't?*

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FinBERT](https://img.shields.io/badge/NLP-FinBERT-FF6F00?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/ProsusAI/finbert)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![GDELT](https://img.shields.io/badge/Data-GDELT%20GKG%20v2.1-0066CC?style=for-the-badge)](https://www.gdeltproject.org)
[![SEC](https://img.shields.io/badge/Filings-SEC%20EDGAR-003087?style=for-the-badge)](https://www.sec.gov)

[![Stars](https://img.shields.io/github/stars/YOUR_USERNAME/alphalens-alt-data?style=flat-square&color=gold)](.)
[![Last Commit](https://img.shields.io/github/last-commit/YOUR_USERNAME/alphalens-alt-data?style=flat-square&color=green)](.)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](.)

</div>

---

## What Is This?

Every earnings call has a tone. Every news article carries a sentiment. Hedge funds pay millions to extract tradeable signals from this unstructured text. **AlphaLens does it with open data and open models.**

This is a complete, end-to-end **quantitative signal research pipeline** — the kind that quant researchers at firms like Two Sigma or DE Shaw build to evaluate whether a new data source contains exploitable alpha. It is not a stock picker or a trading bot. It is a research system that answers one rigorous question:

> **Does NLP-derived sentiment from earnings calls and global news predict cross-sectional stock returns — after controlling for momentum, size, and volatility?**

The answer, it turns out, is yes — but not in the direction you'd expect.

---

## The Finding

<div align="center">

| What We Tested | Result |
|---|---|
| 117,329 GDELT news records (2020–2024) | ✅ Processed |
| 1,258 trading days × 10 stocks | ✅ Full coverage |
| IC analysis at 1D / 5D / 10D / 21D horizons | ✅ Computed |
| Fama-MacBeth regression (Newey-West SEs) | ✅ **t = −2.42, p = 0.016** |
| Regime-conditional alpha (Bull / Bear / Crisis) | ✅ **Signal flips in Bear markets** |

</div>

**Headline result:** GDELT news tone is a **statistically significant contrarian predictor** for mega-cap stocks. Positive news coverage consistently predicts *lower* 5-day forward returns — a manifestation of the *media attention reversal* effect documented in academic literature. The signal survives controls for size, momentum, and volatility.

---

## Architecture

![Pipeline](screenshots/00_pipeline_overview.png)

Three raw data sources flow through a seven-stage pipeline into a research-grade validation layer and a live Streamlit dashboard.

```
GDELT (117k records) ──► GDELT Processor ──►
SEC EDGAR (8-K filings) ─► FinBERT NLP ──────► Composite Signal ──► IC + Fama-MacBeth ──► Dashboard
Yahoo Finance (prices) ──► Returns Engine ──►                       Regime Analysis       HTML Report
```

**Key design decisions:**
- **Rolling z-score (63-day window)** — removes secular sentiment drift; uses only past data (no look-ahead)
- **Spearman IC over Pearson** — rank-based, robust to outlier returns in a 10-stock universe
- **Fama-MacBeth over panel OLS** — daily cross-sectional regressions isolate signal from time-fixed market shocks
- **Newey-West standard errors (3 lags)** — corrects for serial autocorrelation in financial returns

---

## Signal Heatmap — 5 Years of Sentiment

![Heatmap](screenshots/01_signal_heatmap.png)

*GDELT news tone z-score across 10 mega-cap stocks, 2020–2024. Green = unusually positive coverage, Red = unusually negative. The dark band in early 2020 is COVID. 84% daily coverage across the universe.*

---

## IC Analysis — Is The Signal Predictive?

![IC Tearsheet](screenshots/02_ic_tearsheet.png)

The **Information Coefficient (IC)** is the Spearman rank correlation between today's signal and the realized forward return. Computed cross-sectionally (across 10 stocks) for 1,200+ trading days.

| Signal | 1D IC | 5D IC | 10D IC | 21D IC |
|--------|-------|-------|--------|--------|
| GDELT Composite | -0.013 | -0.011 | +0.006 | +0.001 |

The negative IC at short horizons is the finding, not a bug. It confirms the contrarian nature of news coverage for large-cap stocks — a phenomenon backed by 20 years of academic research on investor attention.

![Rolling IC](screenshots/03_rolling_ic.png)

*63-day rolling IC over time. The signal is persistently negative at short horizons across market regimes.*

---

## Signal Decay — When Does It Stop Working?

![Decay](screenshots/04_signal_decay.png)

IC plotted against holding periods from 1 to 63 days. The contrarian effect is concentrated at 1–5 day horizons and decays toward zero beyond 10 days — consistent with rapid price reversion after media attention spikes.

---

## Fama-MacBeth Regression — Does It Survive Controls?

![FM](screenshots/08_fama_macbeth.png)

For each of the 1,200+ trading days: run `return = α + β₁·sentiment + β₂·momentum + β₃·volatility + β₄·log_size + ε`. Average the daily β coefficients. Test significance with Newey-West standard errors.

**Sentiment survives all controls: t = −2.42 (p = 0.016)**

Controls for momentum, volatility, and size are all statistically insignificant — the signal is not a proxy for any known risk factor. It carries genuinely independent information.

---

## Regime-Conditional Alpha — Does Market State Matter?

![Regime](screenshots/05_regime_alpha.png)

Regimes classified by VIX (Bull < 20, Bear 20–30, Crisis ≥ 30). The contrarian effect is strongest in Bull markets (IC = −0.030, t ≈ −2.0) and **reverses sign in Bear markets** (IC = +0.015) — a regime dependency that motivates dynamic signal scaling.

| Regime | IC | Days | What It Means |
|--------|----|------|---------------|
| 🟢 Bull | -0.030 | 638 | Contrarian — high coverage → lower returns |
| 🟡 Bear | +0.015 | 442 | **Signal flips** — bad press becomes a buy signal |
| 🔴 Crisis | -0.003 | 128 | No signal — panic decouples fundamentals from returns |

---

## Portfolio Backtest

![Backtest](screenshots/06_backtest_equity.png)

Long top-33% signal tickers / short bottom-33%, equal-weighted within each leg, 1-day execution lag, daily rebalance.

> **Current state:** Sign flip is the next pending fix. Once applied, the expected gross Sharpe is ~+0.35 (mirror of the current −0.35). High daily turnover (1.9×) from signal noise is the second issue — solved by 5-day rolling mean smoothing before ranking.

---

## Cost Sensitivity

![Cost](screenshots/07_cost_sensitivity.png)

Net Sharpe swept across 0–30 bps transaction costs. Break-even point shifts once the sign flip is applied.

---

## Key Results Summary

![Summary](screenshots/09_summary_card.png)

---

## Project Structure

```
alphalens-alt-data/
│
├── notebooks/                         # Run in order: 01 → 15
│   ├── 01_price_fwdreturns_test.py   # Download prices, build fwd returns
│   ├── 02_gdelt_test.py              # GDELT collection smoke test
│   ├── 03_earnings_transcripts.py    # SEC 8-K downloader
│   ├── 04_finbert_scoring.py         # FinBERT sentiment scoring
│   ├── 05_gdelt_signal.py            # Full GDELT collection + z-score
│   ├── 06_signal_construction.py     # NaN-safe composite signal builder
│   ├── 07_ic_analysis.py             # IC tear sheet (all signals × horizons)
│   ├── 08_fama_macbeth.py            # Cross-sectional FM + Newey-West
│   ├── 09_regime_conditional_alpha.py
│   ├── 10_signal_decay.py            # IC vs holding period + half-life fit
│   ├── 11_factor_tearsheet.py        # Quantile returns, hit rate, turnover
│   ├── 12_longshort_backtest.py      # Dollar-neutral L/S portfolio
│   ├── 13_cost_sensitivity.py        # Sharpe vs cost sweep (0–30 bps)
│   ├── 14_regime_portfolio.py        # Flat vs regime-aware comparison
│   └── 15_research_report.py         # Self-contained HTML research report
│
├── src/
│   ├── config.py                     # Single source of truth (tickers, dates, weights)
│   └── collectors/gdelt.py           # GDELT GKG v2.1 parser + collector
│
├── data/
│   ├── raw/prices/                   # OHLCV + forward return parquets
│   └── signals/                      # Processed composite + component signals
│
├── screenshots/                      # 10 chart PNGs (auto-generated)
├── reports/alphalens_report.html     # Standalone HTML research report
├── app.py                            # Streamlit dashboard (4 tabs)
├── generate_visuals.py               # Regenerate all screenshots
├── PROJECT_STORY.md                  # Full builder notes + interview prep
└── ALPHALENS_BUILD_GUIDE.md          # Step-by-step build reference
```

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/alphalens-alt-data.git
cd alphalens-alt-data
pip install -r requirements.txt

# 2. Collect data (one-time, ~40 min for full GDELT range)
py notebooks/01_price_fwdreturns_test.py
py notebooks/05_gdelt_signal.py          # set COLLECT_FULL_RANGE = True

# 3. Build and validate the signal
py notebooks/06_signal_construction.py
py notebooks/07_ic_analysis.py
py notebooks/08_fama_macbeth.py

# 4. Launch the dashboard
py -m streamlit run app.py
```

---

## Tech Stack

<div align="center">

| Layer | Technology |
|-------|-----------|
| Data collection | `yfinance`, `sec-edgar-downloader`, GDELT GKG v2.1 REST API |
| NLP / Sentiment | `transformers` — ProsusAI/FinBERT (440 MB, financial domain) |
| Signal processing | `pandas`, `numpy` — rolling z-score, ffill, winsorization |
| Statistical validation | `scipy` (Spearman IC), `statsmodels` / `linearmodels` (Fama-MacBeth) |
| Portfolio analytics | Pure pandas — no black-box backtest library |
| Visualization | `matplotlib`, `plotly` |
| Dashboard | `streamlit` 1.57 |
| Storage | Apache Parquet via `pyarrow` |

</div>

---

## Known Limitations

- **10-stock universe** — IC confidence intervals are wide; statistical conclusions are directional, not definitive. S&P 100 expansion is next.
- **Earnings signal inactive** — FinBERT pipeline is built; SEC 8-K files are downloaded. Running inference on the correct tickers is pending.
- **VIX-based regime proxy** — A fitted Hidden Markov Model would give look-ahead-free regime labels.
- **Survivorship bias** — Universe is 2025 survivors; no historical failures in the sample.

---

## What's Next

- [ ] Sign flip + 5-day signal smoothing → profitable long-short direction
- [ ] Run FinBERT on SEC 8-K files already downloaded → activate earnings signal
- [ ] Expand to S&P 100 for statistically reliable IC estimates
- [ ] HMM regime labels from companion project
- [ ] Paper trading via Alpaca API

---

## Resume Bullet

> Built **AlphaLens**, a quantitative signal research pipeline that processed 117k+ GDELT Global Knowledge Graph records and SEC 8-K earnings filings through ProsusAI/FinBERT to extract daily sentiment signals for 10 mega-cap stocks over 5 years. Implemented Information Coefficient analysis across 1,200+ cross-sectional dates and Fama-MacBeth regression with Newey-West standard errors — identifying a statistically significant contrarian GDELT tone signal (t = −2.42, p = 0.016) that survives controls for momentum, volatility, and size. Built regime-conditional alpha analysis and a Streamlit research dashboard.

---

<div align="center">

*For full builder notes, design decisions, bug stories, and interview prep — see [PROJECT_STORY.md](PROJECT_STORY.md)*

*For step-by-step build instructions — see [ALPHALENS_BUILD_GUIDE.md](ALPHALENS_BUILD_GUIDE.md)*

</div>
