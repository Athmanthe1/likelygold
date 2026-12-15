# Weekly Quantitative Self-Audit Report

- **Generated (UTC):** `2026-12-14T18:25:05.687123+00:00`
- **Walk-Forward Window:** `2026-04-03` to `2026-12-14` (`N=200` trading days)
- **Safety Mode:** Strictly **Read-Only** (no production code, `constants.py`, or model weights were modified)

---

## 1. Decision Summary

**Recommended Single Tweak (For Manual Human Approval):** `Slower Conformal Eta` — eta=(0.0010, 0.0015) (single change) (improves Winkler Avg by ₹122.1 while holding 70% Cov at 69.50% and 90% Cov at 89.00%).

---

## 2. Single-Variable Scientific Ablation

| Variant | Single Change Tested | 70% Cov | 90% Cov | 70% Width | MAE (₹) | Winkler Avg | Δ vs Baseline | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (Current) | garch_weight=0.65, eta=(0.0020, 0.0030), all features | 69.50% | 89.50% | ₹3,988 | ₹1,574.3 | ₹8,476.3 | +0.0 | Baseline |
| Blend 50/50 | garch_weight=0.50 (single change) | 69.50% | 89.50% | ₹3,866 | ₹1,554.5 | ₹8,355.4 | -120.9 | BEAT BASELINE |
| Blend 80/20 | garch_weight=0.80 (single change) | 69.50% | 89.50% | ₹4,010 | ₹1,598.4 | ₹8,635.7 | +159.5 | No Improvement |
| Faster Conformal Eta | eta=(0.0035, 0.0045) (single change) | 69.50% | 89.50% | ₹4,159 | ₹1,574.3 | ₹8,604.8 | +128.5 | No Improvement |
| Slower Conformal Eta | eta=(0.0010, 0.0015) (single change) | 69.50% | 89.00% | ₹3,824 | ₹1,574.3 | ₹8,354.2 | -122.1 | BEAT BASELINE |
| Drop Cross-Asset Noise | Drop ['copper_ret_5d', 'silver_ret_5d', 'goldbees_premium_5d', 'goldbees_premium_z22'] (single change) | 69.00% | 89.50% | ₹4,106 | ₹1,626.1 | ₹8,703.2 | +226.9 | No Improvement |

---

## 3. Live Ledger, Failure Triggers & News Context

- **Ledger Entries:** 1 total (0 resolved)
- **Rolling 30d 70% Coverage:** Pending first resolved day
- **Max Consecutive 90% Misses (30d):** 0
- **Market Cache Age:** 18.4 hours

### Failure Triggers
- No failure triggers fired.

### Recent Missed Predictions
- No resolved miss entries recorded yet in `data/ledger.jsonl`.

### Recent Gold News Drivers
- **Takeaway:** Gold prices are declining globally and locally due to a surging US dollar and rate hike concerns.
- India: Gold SWOT: Gold ETF inflows in India surged to a 10-month high [May Push Up]
- India: Gold & Silver Prices Fall: Rupee Gains, Global Weakness [May Pull Down]
- India: Is 18K The New 22K? Wedding Shoppers Trade Purity For Design As Gold Prices Still Bite [Neutral]
- India: Gold Rate Today: MCX Gold Falls 1% on Fed Hike Fears [May Pull Down]
- Global: Gold Price Today: Gold Falls 2.01% on December 14, 2026 [May Pull Down]
- Global: Gold outlook: XAU/USD struggles to find support as dollar extends rally [May Pull Down]
- Global: Gold remains under pressure as US Dollar hits fresh 21-month high [May Pull Down]
- Global: Gold price today slips 0.8% as key central banks decisions loom [Neutral]
