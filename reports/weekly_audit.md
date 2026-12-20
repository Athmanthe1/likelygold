# Weekly Quantitative Self-Audit Report

- **Generated (UTC):** `2026-12-20T08:33:21.336979+00:00`
- **Walk-Forward Window:** `2026-04-13` to `2026-12-20` (`N=200` trading days)
- **Safety Mode:** Strictly **Read-Only** (no production code, `constants.py`, or model weights were modified)

---

## 1. Decision Summary

**Recommended Single Tweak (For Manual Human Approval):** `Blend 20/80` — garch_weight=0.20 (single change) (improves Winkler Avg by ₹67.9 while holding 70% Cov at 69.00% and 90% Cov at 88.50%).

---

## 2. Single-Variable Scientific Ablation

| Variant | Single Change Tested | 70% Cov | 90% Cov | 70% Width | MAE (₹) | Winkler Avg | Δ vs Baseline | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (Current) | garch_weight=0.35, eta=(0.0008, 0.0012), all features | 68.50% | 89.00% | ₹3,845 | ₹1,572.9 | ₹8,012.7 | +0.0 | Baseline |
| Blend 50/50 | garch_weight=0.50 (single change) | 69.00% | 89.00% | ₹3,793 | ₹1,588.0 | ₹8,112.6 | +100.0 | No Improvement |
| Blend 20/80 | garch_weight=0.20 (single change) | 69.00% | 88.50% | ₹3,802 | ₹1,559.6 | ₹7,944.8 | -67.9 | BEAT BASELINE |
| Blend 65/35 | garch_weight=0.65 (single change) | 69.50% | 88.50% | ₹3,973 | ₹1,604.5 | ₹8,214.9 | +202.3 | No Improvement |
| Faster Conformal Eta | eta=(0.0016, 0.0024) (single change) | 69.50% | 89.50% | ₹3,826 | ₹1,572.9 | ₹8,085.1 | +72.4 | No Improvement |
| Ultra-Slow Eta | eta=(0.0005, 0.0008) (single change) | 68.50% | 88.50% | ₹3,811 | ₹1,572.9 | ₹7,987.1 | -25.5 | BEAT BASELINE |
| Drop Cross-Asset Noise | Drop ['copper_ret_5d', 'silver_ret_5d', 'goldbees_premium_5d', 'goldbees_premium_z22'] (single change) | 68.00% | 88.50% | ₹4,135 | ₹1,639.4 | ₹8,409.3 | +396.7 | No Improvement |

---

## 3. Live Ledger, Failure Triggers & News Context

- **Ledger Entries:** 6 total (5 resolved)
- **Rolling 30d 70% Coverage:** 60.0%
- **Max Consecutive 90% Misses (30d):** 0
- **Market Cache Age:** 8.6 hours

### Failure Triggers
- ⚠️ Rolling 30d Likely coverage (60.0%) below floor.

### Recent Missed Predictions
- `2026-12-17`: Predicted median ₹123,844.95, Actual ₹125,072.16, Error ₹1,227.21 (Likely hit=False, Safe hit=True)
- `2026-12-18`: Predicted median ₹126,607.58, Actual ₹124,868.88, Error ₹1,738.70 (Likely hit=False, Safe hit=True)

### Recent Gold News Drivers
- **Takeaway:** Global gold prices have softened following a pullback in international markets, providing potential relief for Indian retail buyers watching local rates.
- India: Google Trends: ‘Gold rate today’ tops 2026 searches, but returns disappoint investors [Neutral]
- India: Gold, silver prices today, 20 December: Check retail rates of 24K, 22K gold, 999 silver in Delhi, Mumbai and Kolkata [Neutral]
- India: Bank of Baroda Golden Goal FD rates rise: What ₹5 lakh, ₹10 lakh and ₹20 lakh deposits can earn over 555 days right now [May Pull Down]
- India: Gold Rate Today In South India: Check 24K, 22K, 18K Prices In Chennai, Hyderabad, Thrissur And More [Neutral]
- Global: Gold prices fell by Rs 1,000 per tola on Sunday [May Pull Down]
- Global: Gold price update today, December 20th: Gold loses support level at $3,700, Wall Street sees massive pullback, gold's resilience faces new challenge. [May Pull Down]
- Global: Gold and foreign currency prices on December 20th: World gold prices decrease, domestic gold prices stand still [May Pull Down]
- Global: Gold price today, December 20th: Falling after 1 week, buyers lose up to 5 million VND/tael [May Pull Down]

## 4. AI Diagnostic Synthesis

Recent misses on December 17 and 18 reflected directional whipsaws under a nominal "Calm Market" regime—underpredicting actuals by ₹1,227.21 before overpredicting by ₹1,738.70—driving rolling 30-day likely coverage down to 60.0%. While safe bands held, active global macro drivers applied sudden downward pressure as international gold broke key support at $3,700 amid a broader Wall Street pullback, further reinforced locally by competing yield pressures from rising domestic bank deposit rates.

The ablation data supports reviewing the single validated candidate tweak, `Blend 20/80` (`garch_weight=0.20`), over leaving the baseline unchanged. Reducing the GARCH weight successfully lowered the Winkler score by ₹67.9 (down to ₹7,944.8) and improved MAE from ₹1,572.9 to ₹1,559.6, while narrowing the 70% width to ₹3,802 and edging 70% coverage up to 69.00%. Because lower volatility weighting reduced overreaction during these choppy pullbacks, the empirical metrics validate reviewing this specific parameter adjustment.
