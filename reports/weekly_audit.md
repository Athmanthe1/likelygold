# Weekly Quantitative Self-Audit Report

- **Generated (UTC):** `2026-12-15T13:34:23.013899+00:00`
- **Walk-Forward Window:** `2026-04-06` to `2026-12-15` (`N=200` trading days)
- **Safety Mode:** Strictly **Read-Only** (no production code, `constants.py`, or model weights were modified)

---

## 1. Decision Summary

**Recommended Single Tweak (For Manual Human Approval):** `Blend 50/50` — garch_weight=0.50 (single change) (improves Winkler Avg by ₹105.7 while holding 70% Cov at 69.00% and 90% Cov at 89.50%).

---

## 2. Single-Variable Scientific Ablation

| Variant | Single Change Tested | 70% Cov | 90% Cov | 70% Width | MAE (₹) | Winkler Avg | Δ vs Baseline | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (Current) | garch_weight=0.65, eta=(0.0020, 0.0030), all features | 69.00% | 89.50% | ₹3,983 | ₹1,576.2 | ₹8,389.7 | +0.0 | Baseline |
| Blend 50/50 | garch_weight=0.50 (single change) | 69.00% | 89.50% | ₹3,989 | ₹1,556.8 | ₹8,283.9 | -105.7 | BEAT BASELINE |
| Blend 80/20 | garch_weight=0.80 (single change) | 69.00% | 89.50% | ₹4,206 | ₹1,600.0 | ₹8,516.2 | +126.5 | No Improvement |
| Faster Conformal Eta | eta=(0.0035, 0.0045) (single change) | 69.50% | 89.50% | ₹3,981 | ₹1,576.2 | ₹8,520.1 | +130.4 | No Improvement |
| Slower Conformal Eta | eta=(0.0010, 0.0015) (single change) | 69.50% | 89.00% | ₹3,847 | ₹1,576.2 | ₹8,288.3 | -101.4 | BEAT BASELINE |
| Drop Cross-Asset Noise | Drop ['copper_ret_5d', 'silver_ret_5d', 'goldbees_premium_5d', 'goldbees_premium_z22'] (single change) | 69.00% | 89.50% | ₹4,144 | ₹1,632.0 | ₹8,683.6 | +293.9 | No Improvement |

---

## 3. Live Ledger, Failure Triggers & News Context

- **Ledger Entries:** 2 total (1 resolved)
- **Rolling 30d 70% Coverage:** 100.0%
- **Max Consecutive 90% Misses (30d):** 0
- **Market Cache Age:** 13.6 hours

### Failure Triggers
- No failure triggers fired.

### Recent Missed Predictions
- No resolved miss entries recorded yet in `data/ledger.jsonl`.

### Recent Gold News Drivers
- **Takeaway:** Domestic gold prices are reacting to currency shifts and import duties while global markets watch US bond yields and inflation data.
- India: Gold Prices Fall in India Amid Strong Rupee & Weak Demand [May Pull Down]
- India: India's official gold imports fall 40% to $25 billion in seven months after import duty hike, but unoffic [May Push Up]
- India: Gold Rises Rs 1,098, Silver Jumps 1.68% in MCX Trade [May Push Up]
- India: India has explored only 30% of gold potential: WGC [Neutral]
- Global: Gold gains 1% as US yields ease ahead of inflation data [May Push Up]
- Global: Gold Loses Its Shine as Investors Look Ahead to 2027. Forecast as of 15.12.2026 [May Pull Down]
- Global: Gold Price Today: XAU/USD Faces Selling Pressure Ahead of US PPI Data [Neutral]
- Global: Gold Price Forecast: XAU/USD buyers gain support from lower bond yields, ignore firm USD [May Push Up]

## 4. AI Diagnostic Synthesis

The ledger reflects stable performance with zero recent misses and a rolling coverage of 1.0 across resolved entries. Active drivers indicate counterbalancing market forces: domestically, price action contends with a stronger rupee and sluggish demand alongside supply friction from a 40% import contraction following duty hikes. Globally, gold is driven by easing US bond yields against pre-inflation and PPI data uncertainty, causing short-term price fluctuations across MCX and spot markets.

The ablation data supports reviewing the single validated candidate tweak, `Blend 50/50` (`garch_weight=0.50`), rather than keeping the baseline unchanged. `Blend 50/50` matches baseline coverage exactly at 69.00% (70% level) and 89.50% (90% level), while reducing point error from an MAE of ₹1,576.2 to ₹1,556.8. Furthermore, it achieved the largest overall metric gain by improving the Winkler Average by ₹105.7 (₹8,283.9 versus ₹8,389.7), demonstrating strictly superior interval scoring without sacrificing nominal coverage.
