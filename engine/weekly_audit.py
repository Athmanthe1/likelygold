"""Read-only weekly scientific ablation & self-audit report generator."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.backtest import (
    DEFAULT_OBJECTIVES_PATH,
    ModelMetrics,
    evaluate_predictions,
    load_objectives,
    run_walk_forward_backtest,
)
from engine.conformal import AdaptiveConformalCalibrator, blend_quantiles
from engine.ingest import DEFAULT_CACHE_PATH, build_daily_panel, load_market_cache
from engine.news_pipeline import DEFAULT_NEWS_PATH
from engine.run_pipeline import DEFAULT_LEDGER_PATH

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "weekly_audit.md"
DEFAULT_GEMINI_AUDIT_MODEL = "gemini-3.8-flash"

NOISY_CROSS_EXCHANGE_COLS: tuple[str, ...] = (
    "copper_ret_5d",
    "silver_ret_5d",
    "goldbees_premium_5d",
    "goldbees_premium_z22",
)


@dataclass(frozen=True)
class AblationCandidate:
    """Single-variable scientific ablation result."""

    name: str
    change_description: str
    metrics: ModelMetrics
    delta_winkler_inr: float
    passes_coverage: bool
    eligible_winner: bool


def _replay_hybrid_from_raw(
    label: str,
    raw_steps: list[dict[str, Any]],
    garch_weight: float,
    eta_likely: float,
    eta_safe: float,
) -> ModelMetrics:
    calibrator = AdaptiveConformalCalibrator(
        eta_likely=eta_likely,
        eta_safe=eta_safe,
        event_widen_multiplier=1.10,
        event_extra_margin=0.0010,
    )
    records: list[dict[str, float]] = []
    for step in raw_steps:
        q_blend = blend_quantiles(step["q_garch"], step["q_lgbm"], garch_weight=garch_weight)
        q_hybrid = calibrator.apply(q_blend, is_macro_event=step["is_macro"], horizon_days=1)
        prev_inr = step["prev_parity_inr"]
        records.append(
            {
                "p05_inr": prev_inr * (1.0 + q_hybrid["p05"]),
                "p15_inr": prev_inr * (1.0 + q_hybrid["p15"]),
                "p50_inr": prev_inr * (1.0 + q_hybrid["p50"]),
                "p85_inr": prev_inr * (1.0 + q_hybrid["p85"]),
                "p95_inr": prev_inr * (1.0 + q_hybrid["p95"]),
                "actual_inr": step["actual_inr"],
            }
        )
        calibrator.update(step["actual_ret"], q_hybrid)
    return evaluate_predictions(label, records)


def run_single_variable_ablation(
    panel: pd.DataFrame,
    objectives: dict[str, Any],
    eval_days: int = 200,
) -> dict[str, Any]:
    """Run chronological single-variable ablation tests against baseline Winkler Score."""
    baseline_res = run_walk_forward_backtest(
        panel,
        eval_days=eval_days,
        garch_weight=0.35,
        eta_likely=0.0008,
        eta_safe=0.0012,
    )
    baseline_metrics: ModelMetrics = baseline_res["models"][2]
    raw_steps = baseline_res["raw_steps"]

    c70 = objectives["coverage_targets"]["likely_band"]
    c90 = objectives["coverage_targets"]["safe_band"]

    def _cov_ok(m: ModelMetrics) -> bool:
        return (
            c70["min_acceptable"] <= m.coverage_70 <= c70["max_acceptable"]
            and c90["min_acceptable"] <= m.coverage_90 <= c90["max_acceptable"]
        )

    candidates: list[AblationCandidate] = []
    base_cov_ok = _cov_ok(baseline_metrics)
    candidates.append(
        AblationCandidate(
            name="Baseline (Current)",
            change_description="garch_weight=0.35, eta=(0.0008, 0.0012), all features",
            metrics=baseline_metrics,
            delta_winkler_inr=0.0,
            passes_coverage=base_cov_ok,
            eligible_winner=False,
        )
    )

    sweep_specs = (
        ("Blend 50/50", "garch_weight=0.50 (single change)", 0.50, 0.0008, 0.0012),
        ("Blend 20/80", "garch_weight=0.20 (single change)", 0.20, 0.0008, 0.0012),
        ("Blend 65/35", "garch_weight=0.65 (single change)", 0.65, 0.0008, 0.0012),
        ("Faster Conformal Eta", "eta=(0.0016, 0.0024) (single change)", 0.35, 0.0016, 0.0024),
        ("Ultra-Slow Eta", "eta=(0.0005, 0.0008) (single change)", 0.35, 0.0005, 0.0008),
    )

    for label, desc, w_g, e_l, e_s in sweep_specs:
        m = _replay_hybrid_from_raw(label, raw_steps, w_g, e_l, e_s)
        delta_w = m.winkler_avg_inr - baseline_metrics.winkler_avg_inr
        cov_ok = _cov_ok(m)
        candidates.append(
            AblationCandidate(
                name=label,
                change_description=desc,
                metrics=m,
                delta_winkler_inr=delta_w,
                passes_coverage=cov_ok,
                eligible_winner=(cov_ok and delta_w < -5.0),
            )
        )

    # Feature drop ablation (re-trains LightGBM without noisy cross-exchange tickers)
    drop_res = run_walk_forward_backtest(
        panel,
        eval_days=eval_days,
        garch_weight=0.35,
        eta_likely=0.0008,
        eta_safe=0.0012,
        drop_feature_cols=NOISY_CROSS_EXCHANGE_COLS,
    )
    drop_metrics: ModelMetrics = drop_res["models"][2]
    drop_delta_w = drop_metrics.winkler_avg_inr - baseline_metrics.winkler_avg_inr
    drop_cov_ok = _cov_ok(drop_metrics)
    candidates.append(
        AblationCandidate(
            name="Drop Cross-Asset Noise",
            change_description=f"Drop {list(NOISY_CROSS_EXCHANGE_COLS)} (single change)",
            metrics=drop_metrics,
            delta_winkler_inr=drop_delta_w,
            passes_coverage=drop_cov_ok,
            eligible_winner=(drop_cov_ok and drop_delta_w < -5.0),
        )
    )

    winners = [c for c in candidates if c.eligible_winner]
    best_candidate = min(winners, key=lambda c: c.delta_winkler_inr) if winners else None

    return {
        "eval_start": baseline_res["eval_start"],
        "eval_end": baseline_res["eval_end"],
        "n_days": baseline_res["n_days"],
        "baseline": candidates[0],
        "candidates": candidates,
        "recommended_candidate": best_candidate,
    }


def inspect_ledger_and_news(
    ledger_path: Path,
    news_path: Path,
    panel: pd.DataFrame,
    objectives: dict[str, Any],
) -> dict[str, Any]:
    """Inspect ledger accuracy, failure triggers, and recent news drivers."""
    entries: list[dict[str, Any]] = []
    if ledger_path.exists():
        with open(ledger_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    entries.append(json.loads(line))

    resolved = [e for e in entries if e.get("resolved")]
    recent_30 = resolved[-30:]
    recent_7 = resolved[-7:]

    # Consecutive 90% misses check
    max_consec_misses = 0
    curr_consec = 0
    for e in recent_30:
        if not e.get("hit_safe", True):
            curr_consec += 1
            max_consec_misses = max(max_consec_misses, curr_consec)
        else:
            curr_consec = 0

    rolling_30_cov = (
        sum(1 for e in recent_30 if e.get("hit_likely")) / len(recent_30)
        if recent_30
        else None
    )
    misses = [
        {
            "date": e.get("target_date"),
            "predicted_median": e.get("predicted_median_24k_10g"),
            "actual": e.get("actual_24k_10g"),
            "error_inr": e.get("error_inr_10g"),
            "hit_likely": e.get("hit_likely"),
            "hit_safe": e.get("hit_safe"),
            "regime": e.get("regime"),
        }
        for e in recent_30
        if not e.get("hit_likely") or not e.get("hit_safe")
    ]

    # Data staleness check
    now_utc = datetime.now(timezone.utc)
    if not panel.empty:
        latest_market_ts = pd.Timestamp(panel.index.max()).to_pydatetime()
        if latest_market_ts.tzinfo is None:
            latest_market_ts = latest_market_ts.replace(tzinfo=timezone.utc)
        staleness_hours = round((now_utc - latest_market_ts).total_seconds() / 3600.0, 1)
    else:
        staleness_hours = 999.0

    triggers = objectives.get("failure_triggers", {})
    alerts: list[str] = []
    if max_consec_misses >= triggers.get("consecutive_safe_band_misses_max", 3):
        alerts.append(f"Consecutive 90% band misses ({max_consec_misses}) reached threshold.")
    if rolling_30_cov is not None and rolling_30_cov < triggers.get("rolling_30d_likely_coverage_min", 0.62):
        alerts.append(f"Rolling 30d Likely coverage ({rolling_30_cov:.1%}) below floor.")
    if staleness_hours > triggers.get("max_source_staleness_hours", 48):
        alerts.append(f"Market cache staleness ({staleness_hours}h) exceeds 48h limit.")

    news_summary: dict[str, Any] = {}
    if news_path.exists():
        with open(news_path, "r", encoding="utf-8") as fh:
            news_data = json.load(fh)
        news_summary = {
            "daily_news_takeaway": news_data.get("daily_news_takeaway"),
            "surprise_shock_alert": news_data.get("surprise_shock_alert"),
            "india_headlines": [
                f"{s['headline']} [{s['sentiment_label']}]" for s in news_data.get("india", [])
            ],
            "global_headlines": [
                f"{s['headline']} [{s['sentiment_label']}]" for s in news_data.get("global", [])
            ],
        }

    return {
        "total_ledger_entries": len(entries),
        "resolved_entries": len(resolved),
        "recent_7_count": len(recent_7),
        "rolling_30_likely_coverage": rolling_30_cov,
        "max_consecutive_safe_misses": max_consec_misses,
        "cache_staleness_hours": staleness_hours,
        "alerts": alerts,
        "recent_misses": misses[-10:],
        "news": news_summary,
    }


def _format_ablation_markdown_table(ablation: dict[str, Any]) -> str:
    lines = [
        "| Variant | Single Change Tested | 70% Cov | 90% Cov | 70% Width | MAE (₹) | Winkler Avg | Δ vs Baseline | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in ablation["candidates"]:
        m = c.metrics
        status = "Baseline" if c.name == "Baseline (Current)" else (
            "BEAT BASELINE" if c.eligible_winner else (
                "No Improvement" if c.passes_coverage else "Cov Out of Band"
            )
        )
        lines.append(
            f"| {c.name} | {c.change_description} | "
            f"{m.coverage_70:.2%} | {m.coverage_90:.2%} | "
            f"₹{m.mean_width_70_inr:,.0f} | ₹{m.mae_inr:,.1f} | "
            f"₹{m.winkler_avg_inr:,.1f} | {c.delta_winkler_inr:+,.1f} | {status} |"
        )
    return "\n".join(lines)


def _deterministic_audit_markdown(
    ablation: dict[str, Any],
    health: dict[str, Any],
    now_utc: datetime,
    ai_note: str | None = None,
) -> str:
    winner = ablation["recommended_candidate"]
    rec_line = (
        f"**Recommended Single Tweak (For Manual Human Approval):** `{winner.name}` — "
        f"{winner.change_description} (improves Winkler Avg by ₹{-winner.delta_winkler_inr:,.1f} "
        f"while holding 70% Cov at {winner.metrics.coverage_70:.2%} and 90% Cov at {winner.metrics.coverage_90:.2%})."
        if winner is not None
        else "**Recommendation:** **Keep baseline unchanged** — no tested single-variable candidate improved Winkler Score while maintaining target empirical coverage."
    )

    ablation_table = _format_ablation_markdown_table(ablation)
    alerts_md = (
        "\n".join(f"- ⚠️ {a}" for a in health["alerts"])
        if health["alerts"]
        else "- No failure triggers fired."
    )

    if health["recent_misses"]:
        misses_md = "\n".join(
            f"- `{m['date']}`: Predicted median ₹{m['predicted_median']:,.2f}, Actual ₹{m['actual']:,.2f}, "
            f"Error ₹{m['error_inr']:,.2f} (Likely hit={m['hit_likely']}, Safe hit={m['hit_safe']})"
            for m in health["recent_misses"]
        )
    else:
        misses_md = "- No resolved miss entries recorded yet in `data/ledger.jsonl`."

    news_info = health.get("news") or {}
    news_md = (
        f"- **Takeaway:** {news_info.get('daily_news_takeaway', 'N/A')}\n"
        + "\n".join(f"- India: {h}" for h in news_info.get("india_headlines", []))
        + ("\n" if news_info.get("india_headlines") else "")
        + "\n".join(f"- Global: {h}" for h in news_info.get("global_headlines", []))
        if news_info
        else "- No `news.json` snapshot found."
    )

    ai_section = f"\n## 4. AI Diagnostic Synthesis\n\n{ai_note.strip()}\n" if ai_note else ""

    return f"""# Weekly Quantitative Self-Audit Report

- **Generated (UTC):** `{now_utc.isoformat()}`
- **Walk-Forward Window:** `{ablation['eval_start']}` to `{ablation['eval_end']}` (`N={ablation['n_days']}` trading days)
- **Safety Mode:** Strictly **Read-Only** (no production code, `constants.py`, or model weights were modified)

---

## 1. Decision Summary

{rec_line}

---

## 2. Single-Variable Scientific Ablation

{ablation_table}

---

## 3. Live Ledger, Failure Triggers & News Context

- **Ledger Entries:** {health['total_ledger_entries']} total ({health['resolved_entries']} resolved)
- **Rolling 30d 70% Coverage:** {f"{health['rolling_30_likely_coverage']:.1%}" if health['rolling_30_likely_coverage'] is not None else "Pending first resolved day"}
- **Max Consecutive 90% Misses (30d):** {health['max_consecutive_safe_misses']}
- **Market Cache Age:** {health['cache_staleness_hours']} hours

### Failure Triggers
{alerts_md}

### Recent Missed Predictions
{misses_md}

### Recent Gold News Drivers
{news_md}
{ai_section}"""


def _synthesize_with_gemini(
    ablation: dict[str, Any],
    health: dict[str, Any],
    api_key: str,
    model_name: str,
) -> str:
    """Make 1 Gemini call to diagnose misses & interpret the ablation table."""
    client = genai.Client(api_key=api_key)
    winner = ablation["recommended_candidate"]
    rec_text = (
        f"Candidate `{winner.name}` ({winner.change_description}) improved Winkler Avg by "
        f"₹{-winner.delta_winkler_inr:,.1f}."
        if winner is not None
        else "Keep baseline unchanged (no candidate beat baseline within coverage guardrails)."
    )

    prompt = f"""You are a senior quantitative reviewer auditing an Indian gold price prediction system.
Based strictly on the empirical data below, write 2 concise Markdown paragraphs (under 180 words total):
1) Diagnose why any misses occurred or what market/news drivers are active this week.
2) Explain whether the ablation supports keeping the baseline unchanged or reviewing the single validated candidate tweak (`{rec_text}`).
Do NOT invent numbers or claim that any code files were modified.

ABLATION TABLE:
{_format_ablation_markdown_table(ablation)}

LEDGER HEALTH & MISSES:
{json.dumps({k: v for k, v in health.items() if k != "news"}, indent=2)}

NEWS CONTEXT:
{json.dumps(health.get("news", {}), indent=2)}
"""
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    text = (response.text or "").strip()
    if not text:
        raise ValueError("Empty Gemini audit response")
    return text


def run_weekly_audit(
    cache_path: Path = DEFAULT_CACHE_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    news_path: Path = DEFAULT_NEWS_PATH,
    objectives_path: Path = DEFAULT_OBJECTIVES_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    eval_days: int = 200,
) -> dict[str, Any]:
    """Run read-only weekly ablation + ledger audit and write reports/weekly_audit.md."""
    now_utc = datetime.now(timezone.utc)
    objectives = load_objectives(objectives_path)
    cache_df = load_market_cache(cache_path)
    panel = build_daily_panel(cache_df)
    if panel.empty:
        raise RuntimeError("Market cache is empty; cannot run weekly audit")

    ablation = run_single_variable_ablation(panel, objectives=objectives, eval_days=eval_days)
    health = inspect_ledger_and_news(ledger_path, news_path, panel, objectives)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_AUDIT_MODEL", DEFAULT_GEMINI_AUDIT_MODEL).strip() or DEFAULT_GEMINI_AUDIT_MODEL
    fallback_model = os.getenv("GEMINI_NEWS_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    ai_note: str | None = None
    ai_used = False

    if api_key:
        try:
            ai_note = _synthesize_with_gemini(ablation, health, api_key=api_key, model_name=model_name)
            ai_used = True
        except Exception as exc:
            err_str = str(exc)
            if fallback_model != model_name and ("503" in err_str or "UNAVAILABLE" in err_str.upper()):
                try:
                    ai_note = _synthesize_with_gemini(ablation, health, api_key=api_key, model_name=fallback_model)
                    ai_used = True
                except Exception as fb_exc:
                    logger.warning("Gemini audit fallback (%s) failed (%s); writing deterministic ablation report", fallback_model, fb_exc)
            else:
                logger.warning("Gemini audit synthesis failed (%s); writing deterministic ablation report", exc)

    report_md = _deterministic_audit_markdown(ablation, health, now_utc=now_utc, ai_note=ai_note)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(report_md)

    return {
        "report_path": str(report_path),
        "recommended": ablation["recommended_candidate"].name if ablation["recommended_candidate"] else "Keep baseline unchanged",
        "ai_used": ai_used,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run read-only weekly quantitative self-audit")
    parser.add_argument("--eval-days", type=int, default=200)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    res = run_weekly_audit(report_path=args.output, eval_days=args.eval_days)
    print(
        f"Weekly audit complete -> {res['report_path']} "
        f"(recommendation={res['recommended']}, ai_used={res['ai_used']})."
    )


if __name__ == "__main__":
    main()
