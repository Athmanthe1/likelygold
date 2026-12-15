# GEMINI.md — India Gold Forecast & News App

## 1. Project Mission
Build a fast, **₹0-cost**, self-auditing web app that tracks live Indian gold rates (24K, 22K, 18K), delivers dominant plain-English price range predictions for tomorrow and the next 7 days, computes interactive target-price odds, and curates daily India + Global gold news.
- **Phase 1 (Now):** Live Indian gold parity, dominant calibrated range predictions, interactive "Will it hit my price?" odds, daily India + Global news, live 30-day accuracy scorecard, and a weekly self-improving audit loop.
- **Phase 2 (Later — architecture-ready):** Area-wise local jeweller store rates and making-charge bill checker backed by Cloudflare D1.

## 2. UI & Plain-English Copywriting Rules (STRICT)
- **Predictions Dominate Above the Fold:** The hero card must occupy primary visual focus immediately on load—large live rupee price, clear overnight move, and a bold visual range bar for tomorrow.
- **Zero Financial Jargon in UI:** End users are everyday Indian gold buyers, not quants. Keep all statistical terminology strictly inside `engine/` and `reports/`.
- **Mandatory Jargon Translation Table:**
  - NEVER show in UI: `GJR-GARCH`, `Conformal`, `Quantile`, `Winkler Score`, `FHS`, `Log-Return`, `Std Dev`, `iNAV`, `Heteroskedasticity`, `Variance`, `Ablation`, `EWMA`.
  - ALWAYS show instead:
    - 70% calibrated band -> **"Likely Range"**
    - 90% calibrated band -> **"Safe Outer Range"**
    - Low/High volatility regime -> **"Calm Market"** / **"Big Swings Expected"**
    - Scheduled macro event -> **"Major News Event Tonight (Prices may jump)"**
    - Simulated target probability -> **"Chance of reaching ₹X"**
    - Conformal empirical coverage -> **"Accuracy Track Record (Last 30 Days)"**
- **Lightweight Single-Page Layout (Vite + React + Tailwind CSS):** Mobile-first, clean fintech aesthetic, fast load, zero bloated sidebars or complex candlestick charts.
  1. **Top Strip:** Purity toggle (`24K` | `22K` | `18K`), Unit (`10g` | `1g`), Tax (`With 3% GST` | `Base Rate`), Live timestamp (IST).
  2. **Dominant Hero Prediction Card:** Live rate, overnight global shift pill, bold horizontal range bar showing **Likely Range** inside **Safe Outer Range**, 1-line market mood badge, and a 1-sentence plain-English takeaway.
  3. **Quick "Will It Hit My Price?" Card:** Simple rupee input + `Tomorrow` / `7 Days` toggle outputting a clean percentage bar calculated client-side from pre-saved return percentiles.
  4. **Today's Gold News (`India` | `Global` tabs):** Strictly 3–4 crisp items per tab: headline, source link, 1-line "What this means for gold", and simple tag (`May Push Up` / `May Pull Down` / `Neutral`).
  5. **Compact Footer:** Live 30-day accuracy tracker (`e.g., 25 of 30 days landed inside our Likely Range`) + subtle disabled badge (`Local Store Rates — Coming Soon`).

## 3. ₹0 Active-Edge Architecture
- **Repository:** Public GitHub repository (unlimited free GitHub Actions minutes).
- **Frontend & Active Edge API:** Hosted on **Cloudflare Workers (with Static Assets)** configured via `web/wrangler.jsonc` (`assets.directory = "./dist"`, `main = "./worker/index.js"`, `assets.run_worker_first = ["/api/*"]`).
  - Static files (`index.html`, JS/CSS, `/data/*.json`) are served directly and unlimited for free.
  - Active Edge endpoint `GET /api/live-rate` runs inside `web/worker/index.js` (respecting the free-tier 10ms CPU limit: NO heavy math or ML in the Worker). It fetches cached live spot gold + USD/INR (3–5 min edge cache), calculates live Indian 24K/22K/18K parity, and re-anchors the pre-computed percentage bands from `latest.json`.
  - Leave a clean placeholder binding comment in `wrangler.jsonc` for Phase 2 Cloudflare D1 (`stores_db`).
- **Scheduled Quant, News & Self-Audit Engine:** Python 3.13 in **GitHub Actions** (`actions/checkout@v7`, `actions/setup-python@v7`).
  - `.github/workflows/update_forecast.yml`: Runs 4x daily (`0 3,7,12,17 * * *` UTC = 8:30 AM, 12:30 PM, 5:30 PM, 10:30 PM IST) + `workflow_dispatch`.
  - `.github/workflows/retrain_weekly.yml`: Runs every Sunday (`0 2 * * 0` UTC) + `workflow_dispatch`.

## 4. Multi-Source Free Data Stack (Resilient Adapter Pattern)
All market ingestion lives behind clean provider adapters in `engine/ingest.py` with automatic fallback, cross-source sanity checks (flagging >2% divergence between spot providers), and incremental local caching in `data/market_cache.parquet`.
- **Live Edge Spot & FX (`web/worker/index.js`):**
  - Gold Spot (`XAU/USD`): Primary = `gold-api.com` (free, real-time, no daily cap) -> Fallback = `Twelve Data` (`XAU/USD`).
  - `USD/INR`: Primary = `Twelve Data` (`USD/INR`, cached 3–5 min at edge to stay well below 800 calls/day) -> Fallback = `Frankfurter API` (`api.frankfurter.dev`).
- **Python Historical & Multi-Exchange Features (`engine/ingest.py`):**
  - **`Twelve Data`:** Primary clean daily OHLC for `XAU/USD`, `USD/INR`, `XAG/USD`, `GLD`, `GDX`.
  - **`yfinance` (Explicitly Integrated):** Pulls global & Indian cross-exchange signals not available cleanly elsewhere:
    - Futures & Options Vol: `GC=F` (COMEX Gold), `SI=F` (Silver), `HG=F` (Copper), `CL=F` (Crude Oil), `^GVZ` (Gold Options IV)
    - Foreign Equities & Macro: `^GSPC` (S&P 500), `^VIX` (US Fear Index), `^TNX` (US 10Y Yield), `DX-Y.NYB` (US Dollar Index), `4GLD.DE` (European Physical Gold)
    - Indian Exchange Proxy: `GOLDBEES.NS`, `GOLDIETF.NS` (NSE Gold ETFs to track real-time domestic premium/discount vs. landed parity)
    - Also acts as secondary fallback for `GC=F` / `INR=X` if `Twelve Data` fails.
  - **`FRED` Direct CSV (`fredgraph.csv?id=...`, zero API key):** Official daily macro backbone (`GVZCLS`, `DFII10` 10Y Real Yield, `DGS10`, `DTWEXBGS`, `DCOILWTICO`).
  - **`Frankfurter API`:** Zero-key `USD/INR` backup.
  - **Indian Retail Benchmark:** Official IBJA AM/PM 24K/22K/18K rate scraper with automatic fallback to deterministic landed parity.
- **News Feeds (`engine/news_pipeline.py`):**
  - Google News RSS (India & Global gold queries) + Economic Times Commodities RSS + Kitco RSS via `feedparser`.
  - **LLM Summarizer:** 1 Gemini API call per scheduled run using free-tier `GEMINI_API_KEY` (configurable env var `GEMINI_NEWS_MODEL`, default `gemini-3.5-flash-lite`). Enforces a strict **Indian Gold Impact Rubric** (Fed cuts / weak INR / geopolitical escalation -> bullish; rising US real yields / strong USD / duty cuts -> bearish) and outputs strict JSON. Graceful fallback: if API fails, publish deduplicated raw RSS headlines without failing the run.

## 5. Mathematical & Quant Engine Rules (`engine/`)
- **Layer 1 — Deterministic Landed-Cost & Purity (`pricing.py`):**
  - Never train models on raw historical INR retail prices (distorted by July 2024 and May 2026 customs duty jumps).
  - Per 10g 24K formula:
    `base_10g = (xau_usd / 31.1035) * 10 * usd_inr`
    `landed_24k = (base_10g * (1 + IMPORT_DUTY_RATE) + local_spread) * (1 + GST_RATE)`
  - Centralize `IMPORT_DUTY_RATE = 0.15`, `GST_RATE = 0.03`, and purity ratios (`22K = 0.916`, `18K = 0.750`) in `engine/config/constants.py`.
- **Layer 2 — Clock-Lag Variance Scaling:** Scale forecast uncertainty to the remaining unobserved UTC hours until the next IBJA benchmark print using empirical hourly variance weights.
- **Layer 3 — Hybrid Forecast Core:**
  - `model_garch.py`: Rolling `GJR-GARCH(1,1)` on `XAU/USD` and `USD/INR` log-returns -> extract standardized residuals -> run 10,000-path **joint** Filtered Historical Simulation (preserving Gold–INR correlation and fat tails).
  - `model_lgbm.py`: Walk-forward `LightGBM` Quantile Regression (`tau = [0.05, 0.15, 0.85, 0.95]`) trained on HAR volatility (1d, 5d, 22d), Garman-Klass range volatility, FRED real yields + `GVZCLS`, `yfinance` cross-market features (`^VIX`, `GDX/GLD`, `GOLDBEES.NS` spread), and calendar flags (`engine/config/calendar.json`: FOMC, US CPI, NFP, RBI MPC, Union Budget, Akshaya Tritiya, Dhanteras, Kharmas, Pitru Paksha).
  - Blend GARCH-FHS + LightGBM quantiles into percentage bands + a compact 101-point empirical CDF array for client-side target-price odds.
- **Layer 4 — Adaptive Conformal Calibration (`conformal.py`):**
  - Online feedback controller updating calibration margin `q_t` daily from actual realized misses/hits so long-run empirical coverage converges to nominal targets (70% Likely, 90% Safe). Proactively widens `q_t` on scheduled macro-event days.
- **Zero Look-Ahead Bias:** Align all features strictly by UTC timestamp in `backtest.py` and `model_lgbm.py` so Day `t` US closes never leak into Day `t` Indian targets.

## 6. Self-Improving Scientific Audit Loop (Read-Only Safety Gate)
- **`engine/config/objectives.yaml`:** Hard numeric success criteria (70% Likely band coverage in `67%–73%`, 90% Safe band in `87%–93%`, overnight nowcast MAE under `₹450/10g`, beat naive GARCH baseline on Winkler Score) and failure triggers (3+ consecutive 90% misses, rolling 30-day coverage below `62%`, or stale data source).
- **`data/ledger.jsonl`:** Immutable daily prediction log (UTC timestamp, active data sources, inputs, predicted bands, regime, news sentiment) with next-day backfill of actual realized IBJA/parity outcome and rupee error. Drives `scorecard.json`.
- **Weekly Self-Audit (`engine/weekly_audit.py`):**
  - Runs a **single-variable scientific ablation** on chronological walk-forward data (testing ONE parameter or feature toggle at a time—e.g., GARCH/LGBM blend weight, conformal step size `eta`, or dropping/adding a noisy `yfinance` ticker—against baseline Winkler Score).
  - Makes 1 free-tier Gemini API call (`GEMINI_AUDIT_MODEL`, default `gemini-3.8-flash`) with the week's missed ledger entries, news context, and ablation table to write **`reports/weekly_audit.md`** diagnosing *why* misses happened and recommending at most one validated parameter tweak.
  - **CRITICAL GUARDRAIL:** Strictly **read-only**. The weekly audit NEVER silently mutates production model code or `constants.py`—it writes `reports/weekly_audit.md` (and optionally opens a review PR) for manual human approval.

## 7. Security & Repo Hygiene (Public Repo)
- NEVER hardcode or commit API keys or `.env` files. Create `.gitignore` on Milestone 1 excluding `.env`, `.env.*`, `__pycache__/`, `.pytest_cache/`, `node_modules/`, `web/dist/`, `.wrangler/`.
- All API keys (`GEMINI_API_KEY`, `TWELVE_DATA_API_KEY`) must be read strictly from environment variables / GitHub Secrets / Cloudflare Worker Secrets.
- Validate all emitted JSON files (`latest.json`, `news.json`, `scorecard.json`) against strict schemas before committing.
- Maintain `tests/` with `pytest` covering: purity & GST math, multi-source fallback behavior, zero look-ahead timestamp alignment, conformal update logic, and JSON schema compliance.

## 8. Directory Structure
```text
.
├── GEMINI.md
├── .gitignore
├── .github/workflows/
│   ├── update_forecast.yml
│   └── retrain_weekly.yml
├── data/
│   ├── market_cache.parquet
│   └── ledger.jsonl
├── reports/
│   └── weekly_audit.md
├── engine/
│   ├── requirements.txt
│   ├── config/
│   │   ├── constants.py
│   │   ├── objectives.yaml
│   │   └── calendar.json
│   ├── ingest.py
│   ├── pricing.py
│   ├── model_garch.py
│   ├── model_lgbm.py
│   ├── conformal.py
│   ├── news_pipeline.py
│   ├── run_pipeline.py
│   ├── backtest.py
│   └── weekly_audit.py
├── tests/
└── web/
    ├── wrangler.jsonc
    ├── worker/
    │   └── index.js
    ├── public/
    │   └── data/ (latest.json, news.json, scorecard.json)
    └── src/