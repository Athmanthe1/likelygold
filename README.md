<div align="center">

<img src="web/public/favicon.svg" alt="LikelyGold Logo" width="84" height="84" />

# LikelyGold

**Live Indian Gold Parity & Statistical Price Range Outlook — *Likely ranges, not guarantees.***

**[Live App → likelygold.likelygold.workers.dev](https://likelygold.likelygold.workers.dev/)**

[![Architecture](https://img.shields.io/badge/%E2%82%B90_Architecture-Cloudflare_Workers_+_GitHub_Actions-E5B84B?style=flat-square&labelColor=0D121A)](DEPLOYMENT.md)
[![Backtest](https://img.shields.io/badge/450--Day_Walk--Forward-69.8%25_%7C_89.8%25_Coverage-22C55E?style=flat-square&labelColor=0D121A)](#quantitative-model--architecture-deep-dive)
[![Tests](https://img.shields.io/badge/Tests-43_Python_%2B_6_Frontend_Passing-3B82F6?style=flat-square&labelColor=0D121A)](#repository-structure)

</div>

---

## Why LikelyGold?

Most gold price sites show either a stale morning table or a fake "exact tomorrow price." Gold markets don't work like that — overnight US yields, dollar swings, and rupee moves constantly shift prices.

**LikelyGold** gives everyday Indian buyers a **₹0-cost, self-auditing** view of:

- **Live Parity Rates (`24K` · `22K` · `18K`):** Instant `10g` / `1g` pricing with or without `3% GST`, re-anchored at the edge every 3 minutes via `/api/live-rate`.
- **Calibrated Price Ranges (Zero Jargon):** Clear **Likely Range** (70% target) and **Safe Outer Range** (90% target) for **Tomorrow**, plus an interactive **7-Day Outlook Cone** (with an explicit uncertainty warning).
- **"Will It Hit My Price?" Simulator:** Enter any target ₹ rate and simulate thousands of market paths client-side to see the estimated odds.
- **Daily Gold News (`India` & `Global`):** Curated headlines summarized in plain English with clear impact tags (`May Push Up`, `May Pull Down`, `Neutral`).
- **Public 30-Day Accuracy Track Record:** Every daily forecast is logged before market close and automatically graded the next day.

---

## Quick Start (Local)

```bash
# 1. Start the full stack locally (Built UI + Cloudflare Worker /api/live-rate)
cd web
npm install
npm run build
npx wrangler dev
```

Open `http://localhost:8787` (`GET /api/live-rate` serves live parity quotes).

To refresh forecast JSONs and news locally before building:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r engine/requirements.txt
python engine/run_pipeline.py
```

For full public GitHub + Cloudflare deployment instructions and security hardening, see **[DEPLOYMENT.md](DEPLOYMENT.md)**.

---

## Quantitative Model & Architecture (Deep Dive)

Below is the complete mathematical, data-engineering, and systems specification powering **LikelyGold** under the hood.

### System Dataflow (`₹0` Active-Edge Stack)

```mermaid
flowchart LR
    subgraph GH["GitHub Actions (4x Daily + Weekly)"]
        ING["engine/ingest.py\nTwelveData · yfinance · FRED · IBJA"] --> PARQ["data/market_cache.parquet"]
        PARQ --> GARCH["model_garch.py\nGJR-GARCH(1,1) + 10k Joint FHS"]
        PARQ --> LGBM["model_lgbm.py\nUTC-Aligned Quantile GBDT"]
        GARCH --> CONF["conformal.py\nAdaptive ACI + Macro Widening"]
        LGBM --> CONF
        CONF --> PIPE["run_pipeline.py\nlatest.json · scorecard.json · ledger.jsonl"]
        RSS["news_pipeline.py\nRSS + Gemini Structured JSON"] --> NEWS["news.json"]
        PARQ --> AUDIT["weekly_audit.py\nRead-Only Single-Variable Ablation"]
    end

    subgraph CF["Cloudflare Workers (<10ms CPU Edge)"]
        PIPE --> ASSETS["Static Assets (web/dist)"]
        NEWS --> ASSETS
        LIVE["GET /api/live-rate\ngold-api · TwelveData · Frankfurter\n(180s Edge Cache)"] --> UI["React + Tailwind Terminal UI"]
        ASSETS --> UI
    end
```

---

### Layer 1 — Duty-Adjusted Landed Parity (`engine/pricing.py`)

Raw historical Indian retail prices contain structural step breaks from customs-duty policy shocks (e.g., July 2024 and May 2026). All statistical models train strictly on **continuous duty-adjusted landed parity** derived from global spot `XAU/USD` ($S_t$) and `USD/INR` ($F_t$):

$$\text{Base}_{10\text{g}, t} = \left(\frac{S_t}{31.1035}\right) \times 10 \times F_t$$

$$\text{Landed}_{24\text{K}, 10\text{g}, t} = \left(\text{Base}_{10\text{g}, t} \cdot (1 + d_{\text{import}}) + \delta_{\text{spread}}\right) \cdot (1 + \tau_{\text{GST}})$$

Centralized constants (`engine/config/constants.py`):
- `TROY_OUNCE_IN_GRAMS = 31.1035`
- `IMPORT_DUTY_RATE` ($d_{\text{import}}$) $= 0.15$
- `GST_RATE` ($\tau_{\text{GST}}$) $= 0.03$
- Purity scaling factors: `24K = 1.000`, `22K = 0.916`, `18K = 0.750`

---

### Layer 2 — Clock-Lag Intraday Variance Scaling (`engine/model_garch.py`)

Because predictions are emitted at scheduled UTC runs ahead of the Indian IBJA benchmark print (`next_ibja_utc_hour = 11.5`), remaining unobserved intraday variance is scaled using an empirical 24-hour UTC variance share profile $w_0, \dots, w_{23}$ ($\sum_{h=0}^{23} w_h = 1$) capturing Asia (`00–06 UTC`), London/IBJA (`07–11 UTC`), and COMEX/US macro releases (`12–17 UTC`):

$$\text{scale}(h_{\text{now}}) = \max\left(0.35,\; \min\left(1.0,\; \sqrt{\sum_{k=0}^{\Delta h - 1} w_{(h_{\text{now}} + k) \bmod 24}}\right)\right)$$

For the 1-day horizon, simulated return deviations from the median are contracted by $\text{scale}(h_{\text{now}})$ so late-day runs tighten remaining overnight uncertainty naturally.

---

### Layer 3A — Joint GJR-GARCH(1,1) + Filtered Historical Simulation (`engine/model_garch.py`)

To capture asymmetric volatility clustering, fat tails, and cross-asset dependence between spot gold and USD/INR:

1. **Marginal Conditional Volatility:** Separate `GJR-GARCH(1,1)` models with Student-$t$ innovations are fit on percentage log-returns $r_t = 100 \ln(P_t / P_{t-1})$ for both `XAU/USD` and `USD/INR`:

   $$r_t = \mu + e_t, \qquad h_t = \omega + \left(\alpha + \gamma \cdot \mathbb{I}_{\{e_{t-1} < 0\}}\right) e_{t-1}^2 + \beta h_{t-1}$$

   Stationarity is enforced by shrinking $(\alpha, \gamma, \beta)$ whenever persistence $\alpha + 0.5\gamma + \beta \ge 0.995$, with an EWMA ($\lambda = 0.94$) fallback on ill-conditioned windows.

2. **Joint Filtered Historical Simulation ($N = 10{,}000$ paths):** Standardized empirical residuals $(z^{\text{XAU}}_t, z^{\text{FX}}_t)$ are aligned on common trading timestamps and resampled **jointly as pairs** at each step $s \in \{1, \dots, H\}$ ($H \in \{1, 7\}$). This preserves nonlinear tail co-movement without assuming Gaussian correlation.

3. **Exact Parity Return Mapping:** Simulated cumulative log-returns $(R^{\text{XAU}}_i, R^{\text{FX}}_i)$ are converted into simple 24K Indian landed returns:

   $$R^{\text{parity}}_i = \exp\left(R^{\text{XAU}}_i + R^{\text{FX}}_i\right) - 1$$

---

### Layer 3B — Zero-Look-Ahead Walk-Forward LightGBM Quantiles (`engine/model_lgbm.py`)

Five independent gradient-boosted quantile regressors ($\tau \in \{0.05, 0.15, 0.50, 0.85, 0.95\}$, `n_estimators=120`, `learning_rate=0.04`, `num_leaves=15`, `min_child_samples=25`, L1/L2 regularized) predict conditional return quantiles directly.

- **Strict UTC Timestamp Alignment (`align_features_strictly_utc`):** Every market series is lagged dynamically against `target_decision_hour_utc = 6.5` using its true global close / publication timestamp (`COLUMN_AVAILABILITY_UTC_HOURS`):
  - NSE India ETFs (`GOLDBEES.NS`, `GOLDIETF.NS`): `10:00 UTC` ($\text{lag} \ge 1$)
  - European Xetra (`4GLD.DE`): `16:30 UTC` ($\text{lag} \ge 1$)
  - COMEX / US Equities / FX (`XAU/USD`, `USD/INR`, `GLD`, `GDX`, `GC=F`, `SI=F`, `HG=F`, `CL=F`, `^GVZ`, `^VIX`, `^TNX`, `DX-Y.NYB`): `21:00 UTC` ($\text{lag} \ge 1$)
  - FRED Macro Series (`DFII10` 10Y Real Yield, `DGS10`, `GVZCLS`, `DTWEXBGS`, `DCOILWTICO`): `+38h` T+1 publication offset ($\text{lag} \ge 2$)
- **Feature Families:**
  - **HAR Volatility & Momentum:** `1d`, `5d`, `22d` parity/XAU/FX returns and realized volatility.
  - **Range Volatility:** 5-day and 22-day Garman-Klass estimators $\sqrt{\frac{1}{W}\sum \left[\frac{1}{2}\ln^2(H/L) - (2\ln 2 - 1)\ln^2(C/O)\right]}$.
  - **Cross-Market Macro & Domestic Spread:** 10Y US real yields + 5d changes, `^VIX`, `GVZCLS`, `GDX/GLD` miner-to-bullion ratio, and `GOLDBEES.NS` domestic ETF premium $z$-score.
  - **Deterministic Calendar (`engine/config/calendar.json`):** FOMC, US CPI, NFP, RBI MPC, Union Budget, Indian festivals (Akshaya Tritiya, Dhanteras), and seasonally subdued windows (Kharmas, Pitru Paksha).

---

### Layer 4 — Convex Blending, Adaptive Conformal Calibration & Empirical CDF (`engine/conformal.py`)

Raw quantiles from GARCH-FHS ($w_g = 0.65$) and LightGBM ($1 - w_g = 0.35$) are blended per quantile level, sorted to prevent quantile crossing, and calibrated via **Adaptive Conformal Inference (ACI)**:

$$q_{t+1} = \text{clip}\Big(q_t + \eta \cdot (\text{err}_t - \alpha),\; -0.015,\; 0.040\Big)$$

- **70% Likely Band:** $\alpha_{\text{likely}} = 0.30$, online step $\eta_{\text{likely}} = 0.0020$
- **90% Safe Outer Band:** $\alpha_{\text{safe}} = 0.10$, online step $\eta_{\text{safe}} = 0.0030$
- **Scheduled Macro-Event Widening:** On catalyst dates (`is_macro_event=True`), bands expand symmetrically by $1.10\times$ around the median plus a $\pm 0.0010\sqrt{H}$ safety margin.
- **Client-Side Target Odds (`cdf_101`):** Calibrated 5-point quantiles are interpolated with linear tail extrapolation onto a monotonic 101-point grid ($p = 0.00, 0.01, \dots, 1.00$), enabling exact client-side probability queries $P(R \le r_{\text{target}})$ in <1ms with zero server compute.

---

### Empirical Walk-Forward Performance (`engine/backtest.py`)

Evaluated strictly out-of-sample over **$N = 450$ trading days (`2025-04-17` to `2026-12-14`)**:

| Model Variant | 70% Coverage | 90% Coverage | 70% Width | 90% Width | MAE (₹/10g) | Winkler Avg |
|---|---:|---:|---:|---:|---:|---:|
| Baseline GJR-GARCH FHS | `66.67%` | `85.11%` | `₹3,673` | `₹6,208` | `₹1,618.7` | `₹8,416.7` |
| LightGBM Quantile Reg | `62.22%` | `80.44%` | `₹3,209` | `₹5,226` | `₹1,529.7` | `₹8,317.0` |
| **Hybrid + Conformal (Prod)** | **`69.78%`** | **`89.78%`** | `₹3,990` | `₹6,978` | `₹1,574.5` | **`₹8,273.8`** |

All acceptance gates in `engine/config/objectives.yaml` pass (`67%–73%` 70-band coverage, `87%–93%` 90-band coverage, 24h MAE `<= ₹2,000`, and beating naive GARCH on Winkler Score).

---

### Self-Improving Read-Only Weekly Audit (`engine/weekly_audit.py`)

Every Sunday (`02:00 UTC`), `retrain_weekly.yml` runs a **single-variable scientific ablation** (testing one parameter change at a time—e.g. blend weights, conformal step $\eta$, or feature drops—against baseline Winkler Score), checks failure triggers, and uses Gemini (`GEMINI_AUDIT_MODEL`) to write a diagnostic report to `reports/weekly_audit.md`.

> **Safety Guardrail:** `weekly_audit.py` is strictly **read-only**. It never mutates `constants.py` or production model parameters automatically—any recommended tweak requires manual human review.

---

## Repository Structure

```text
.
├── .github/workflows/
│   ├── update_forecast.yml   # 4x daily forecast, news, and ledger backfill
│   └── retrain_weekly.yml    # Weekly cache sync, backtest, and read-only audit
├── data/
│   ├── market_cache.parquet  # Multi-source daily OHLC & macro feature cache
│   └── ledger.jsonl          # Immutable prediction & realized outcome log
├── engine/
│   ├── config/               # constants.py, objectives.yaml, calendar.json
│   ├── ingest.py             # Multi-provider adapters + spike/divergence guards
│   ├── pricing.py            # Duty-adjusted parity & GST/purity rate tables
│   ├── model_garch.py        # GJR-GARCH(1,1) + 10k joint FHS + clock-lag scaling
│   ├── model_lgbm.py         # UTC-aligned LightGBM quantile models
│   ├── conformal.py          # Adaptive Conformal Inference & 101-pt CDF builder
│   ├── news_pipeline.py      # RSS feeds + Gemini structured impact rubric
│   ├── run_pipeline.py       # Production inference, backfill & schema checks
│   ├── backtest.py           # Chronological walk-forward evaluator
│   └── weekly_audit.py       # Read-only weekly ablation & diagnostic report
├── reports/
│   └── weekly_audit.md       # Latest weekly audit & ablation table
├── tests/                    # 43 pytest unit & integration tests
├── web/
│   ├── wrangler.jsonc        # Cloudflare Workers + Static Assets config
│   ├── worker/index.js       # <10ms CPU edge /api/live-rate endpoint
│   ├── public/data/          # latest.json, news.json, scorecard.json
│   └── src/                  # React + Vite + Tailwind v4 terminal UI + 6 Vitest tests
├── DEPLOYMENT.md             # Step-by-step GitHub + Cloudflare deployment & security guide
└── GEMINI.md                 # Project architecture & UI/quant rules
```
