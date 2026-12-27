# Weekly Quantitative Self-Audit Report

- **Generated (UTC):** `2026-12-27T09:09:46.170399+00:00`
- **Walk-Forward Window:** `2026-04-22` to `2026-12-27` (`N=200` trading days)
- **Safety Mode:** Strictly **Read-Only** (no production code, `constants.py`, or model weights were modified)

---

## 1. Decision Summary

**Recommended Single Tweak (For Manual Human Approval):** `Disable Additive Guard` — use_additive_guard=False pure Hedge+HPD (single change) (improves Winkler Avg by ₹39.5 while holding 70% Cov at 71.00% and 90% Cov at 89.50%).

---

## 2. Single-Variable Scientific Ablation

| Variant | Single Change Tested | 70% Cov | 90% Cov | 70% Width | MAE (₹) | Winkler Avg | Δ vs Baseline | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (Current) | Hedge weights, Bounded Guard (lambda=0.985), HPD=True | 68.00% | 89.50% | ₹3,833 | ₹1,544.1 | ₹7,904.4 | +0.0 | Baseline |
| Equal Fixed Blend | Fixed (0.34, 0.33, 0.33) instead of Hedge (single change) | 68.50% | 88.50% | ₹3,962 | ₹1,556.6 | ₹8,156.8 | +252.4 | No Improvement |
| Disable HPD Search | use_hpd=False equal-tailed intervals (single change) | 70.00% | 89.00% | ₹3,872 | ₹1,544.1 | ₹7,931.7 | +27.3 | No Improvement |
| Disable Additive Guard | use_additive_guard=False pure Hedge+HPD (single change) | 71.00% | 89.50% | ₹3,971 | ₹1,544.1 | ₹7,864.9 | -39.5 | BEAT BASELINE |
| Faster Guard Decay | ew_lambda=0.970 (single change) | 68.50% | 89.50% | ₹3,849 | ₹1,544.1 | ₹7,884.4 | -20.0 | BEAT BASELINE |
| Slower Guard Decay | ew_lambda=0.992 (single change) | 68.00% | 89.50% | ₹3,783 | ₹1,544.1 | ₹7,906.3 | +1.9 | No Improvement |
| Drop Cross-Asset Noise | Drop ['goldbees_premium_z22', 'xau_xag_ratio_ret_5d'] (single change) | 69.50% | 87.50% | ₹4,080 | ₹1,611.6 | ₹8,341.2 | +436.8 | No Improvement |

---

## 3. Live Ledger, Failure Triggers & News Context

- **Ledger Entries:** 12 total (10 resolved)
- **Rolling 30d 70% Coverage:** 70.0%
- **Max Consecutive 90% Misses (30d):** 1
- **Market Cache Age:** 9.2 hours

### Failure Triggers
- No failure triggers fired.

### Recent Missed Predictions
- `2026-12-17`: Predicted median ₹123,844.95, Actual ₹125,072.16, Error ₹1,227.21 (Likely hit=False, Safe hit=True)
- `2026-12-18`: Predicted median ₹126,607.58, Actual ₹124,868.88, Error ₹1,738.70 (Likely hit=False, Safe hit=True)
- `2026-12-22`: Predicted median ₹124,667.32, Actual ₹123,309.04, Error ₹1,358.28 (Likely hit=False, Safe hit=False)

### Recent Gold News Drivers
- **Takeaway:** Domestic wedding demand and steady international price trends keep the gold market well-supported for everyday buyers.
- India: Gold rate today (December 27, 2026): Check 24k, 22k, 20k and 18k gold jewellery prices from IBJA, Malabar [Neutral]
- India: Gold Rate Today In India: Gold Prices Rise Over 340% in 10 Years, 2027 Outlook and Investment Risks [May Push Up]
- India: Gold Rate Today in Delhi: 24K, 22K and 18K Prices, Wedding Demand and New Year Buying Outlook [May Push Up]
- India: Gold, silver price prediction forecast 2027: Experts forecast rates for New Year as bullion rises before 2026 ends [May Push Up]
- Global: Gold price rises by Tk1,575 per bhori after two consecutive cuts [May Push Up]
- Global: Gold price declines by Rs1,000 per tola [May Pull Down]
- Global: Gold price hits $4,390 as Ghana’s export outlook strengthens [May Push Up]
- Global: Gold Price Today, December 27: 24K gold costliest in Chennai, cheapest in Delhi; check 22K, 18K rates across cities [Neutral]

## 4. AI Diagnostic Synthesis

Recent interval misses on December 17, 18, and 22 occurred under a "Calm Market" regime with errors ranging from ₹1,227.21 to ₹1,738.70, culminating in a safe-band breach on December 22 (actual ₹123,309.04 vs predicted ₹124,667.32). Market drivers are primarily structural rather than shock-driven, as domestic wedding demand and year-end bullion buying maintain upward support alongside steady global prices near $4,390, with no active surprise shock alerts recorded.

The ablation data supports reviewing the single validated candidate tweak, `Disable Additive Guard` (`use_additive_guard=False`), rather than keeping the baseline unchanged. This variant delivers the optimal overall calibration, improving the Winkler Average by ₹39.5 (₹7,864.9 versus ₹7,904.4 baseline) and raising 70% coverage from an under-target 68.00% to 71.00% at identical MAE (₹1,544.1). Although 70% width expands slightly from ₹3,833 to ₹3,971, the penalty reduction and nominal coverage gains empirically warrant evaluating this transition.
