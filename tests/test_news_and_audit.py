"""Unit tests for Milestone 3 news pipeline, weekly self-audit, and GitHub workflows."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import yaml

from engine import news_pipeline, weekly_audit


def _sample_rss_xml(items: list[tuple[str, str, str, str]]) -> bytes:
    now_rfc = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S +0000")
    entries_xml = "\n".join(
        f"""
        <item>
          <title>{title}</title>
          <link>{link}</link>
          <pubDate>{now_rfc}</pubDate>
          <description>{desc}</description>
        </item>
        """
        for title, link, desc, _ in items
    )
    return f"""<?xml version="1.0" encoding="UTF-8" ?>
    <rss version="2.0"><channel><title>Test Feed</title>{entries_xml}</channel></rss>
    """.encode("utf-8")


def test_rss_deduplication_and_gold_keyword_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    raw_items = [
        news_pipeline.RawNewsItem("india", "Gold prices jump in Mumbai on weak rupee", "ET", "https://a.com/1", "2026-12-14T10:00:00+00:00", ""),
        news_pipeline.RawNewsItem("india", "Gold prices jump in Mumbai on weak rupee today", "Mint", "https://b.com/2", "2026-12-14T10:05:00+00:00", ""),
        news_pipeline.RawNewsItem("india", "RBI keeps rates steady as festive bullion demand rises", "BS", "https://c.com/3", "2026-12-14T09:00:00+00:00", ""),
    ]
    deduped = news_pipeline.deduplicate_news_items(raw_items)
    assert len(deduped) == 2

    # Mock ET Commodities feed containing non-gold agricultural item + gold item
    rss_bytes = _sample_rss_xml(
        [
            ("Jeera futures slide on weak export demand", "https://et.com/jeera", "Spice market update", ""),
            ("MCX Gold climbs as US dollar softens", "https://et.com/gold", "Bullion gains in India", ""),
        ]
    )
    mock_resp = MagicMock()
    mock_resp.content = rss_bytes
    mock_resp.raise_for_status = MagicMock()
    monkeypatch.setattr(news_pipeline.requests, "get", lambda *a, **k: mock_resp)

    fetched = news_pipeline.fetch_rss_candidates(
        "india",
        feeds=(("Economic Times Commodities", "https://example.com/rss", True),),
    )
    assert len(fetched) == 1
    assert "MCX Gold" in fetched[0].headline

    # Verify non-ASCII mirror rejection and source alias normalization
    mixed_rss = _sample_rss_xml(
        [
            ("Gold rises in Asia - www.investing.com", "https://inv/1", "Bullion gains", ""),
            ("الذهب يرتفع عالميا - شبكة تواصل الإخبارية", "https://arb/1", "Arabic mirror", ""),
        ]
    )
    mock_resp.content = mixed_rss
    cleaned = news_pipeline.fetch_rss_candidates(
        "global",
        feeds=(("Investing.com", "https://example.com/global", False),),
    )
    assert len(cleaned) == 1
    assert cleaned[0].source == "Investing.com"


def test_news_pipeline_gemini_structured_json_parsing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    india_rss = _sample_rss_xml(
        [
            ("Rupee weakens past 92 against USD - Mint", "https://in/1", "FX pressure lifts domestic bullion", ""),
            ("Jewellers see steady wedding gold buying - ET", "https://in/2", "Retail demand holds", ""),
            ("IBJA 24K gold rate edges higher - BS", "https://in/3", "Domestic benchmark update", ""),
        ]
    )
    global_rss = _sample_rss_xml(
        [
            ("Fed signals rate cut path in 2027 - Reuters", "https://gl/1", "Dovish remarks boost gold", ""),
            ("Central banks add bullion reserves - Kitco", "https://gl/2", "Reserve diversification", ""),
            ("US real yields dip after CPI print - Bloomberg", "https://gl/3", "Lower real yields support XAU", ""),
        ]
    )

    def fake_get(url: str, **kwargs):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.content = india_rss if "IN" in url or "indiatimes" in url else global_rss
        return resp

    monkeypatch.setattr(news_pipeline.requests, "get", fake_get)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")

    llm_json = json.dumps(
        {
            "india_stories": [
                {"candidate_id": 0, "impact_summary": "A weaker rupee makes imported gold costlier in India.", "sentiment_label": "May Push Up"},
                {"candidate_id": 1, "impact_summary": "Steady wedding demand supports local jeweller prices.", "sentiment_label": "May Push Up"},
                {"candidate_id": 2, "impact_summary": "Domestic benchmark rates edged higher modestly.", "sentiment_label": "Neutral"},
            ],
            "global_stories": [
                {"candidate_id": 100, "impact_summary": "Lower expected US interest rates generally lift gold.", "sentiment_label": "May Push Up"},
                {"candidate_id": 101, "impact_summary": "Central bank buying underpins global gold demand.", "sentiment_label": "May Push Up"},
                {"candidate_id": 102, "impact_summary": "Softer US yields make non-yielding gold more attractive.", "sentiment_label": "May Push Up"},
            ],
            "surprise_shock_alert": None,
            "daily_news_takeaway": "A softer rupee and dovish Fed signals are supporting gold prices today.",
        }
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text=llm_json)
    monkeypatch.setattr(news_pipeline.genai, "Client", lambda api_key: mock_client)

    out_path = tmp_path / "news.json"
    res = news_pipeline.run_news_pipeline(output_path=out_path)
    assert out_path.exists()
    assert res["ai_summarized"] is True
    assert len(res["india"]) == 3
    assert len(res["global"]) == 3
    assert res["india"][0]["sentiment_label"] == "May Push Up"
    news_pipeline.validate_news_schema(res)


def test_news_pipeline_graceful_fallback_on_api_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rss_bytes = _sample_rss_xml(
        [
            ("Gold holds firm ahead of Fed meeting", "https://ex/1", "Bullion steady", ""),
            ("Silver and gold trade rangebound", "https://ex/2", "Precious metals calm", ""),
            ("Domestic gold rates steady in Delhi", "https://ex/3", "Jewellers report normal trade", ""),
        ]
    )
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.content = rss_bytes
    monkeypatch.setattr(news_pipeline.requests, "get", lambda *a, **k: resp)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("429 quota exceeded")
    monkeypatch.setattr(news_pipeline.genai, "Client", lambda api_key: mock_client)

    out_path = tmp_path / "news.json"
    res = news_pipeline.run_news_pipeline(output_path=out_path)
    assert res["ai_summarized"] is False
    assert len(res["india"]) == 3
    assert all(item["sentiment_label"] == "Neutral" for item in res["india"])
    news_pipeline.validate_news_schema(res)


def test_news_schema_rejects_banned_jargon() -> None:
    bad_news = {
        "schema_version": "1.0",
        "generated_at_utc": "2026-12-14T00:00:00+00:00",
        "ai_summarized": True,
        "surprise_shock_alert": None,
        "daily_news_takeaway": "GJR-GARCH variance is elevated.",
        "india": [],
        "global": [],
    }
    with pytest.raises(ValueError, match="Forbidden UI jargon"):
        news_pipeline.validate_news_schema(bad_news)

    # Normal words containing short substrings (e.g. Scandinavia -> inav) or opaque URLs must pass
    ok_news = {
        "schema_version": "1.0",
        "generated_at_utc": "2026-12-14T00:00:00+00:00",
        "ai_summarized": False,
        "surprise_shock_alert": None,
        "daily_news_takeaway": "Gold steadied across Scandinavia and Newmarket trading.",
        "india": [
            {
                "headline": "Gold demand holds in India",
                "source": "Livemint",
                "url": "https://news.google.com/rss/articles/CBMifhsEWMAinav123",
                "published_at": "2026-12-14T00:00:00+00:00",
                "impact_summary": "Steady demand supports local bullion.",
                "sentiment_label": "Neutral",
            }
        ],
        "global": [],
    }
    news_pipeline.validate_news_schema(ok_news)


def test_news_pipeline_falls_back_when_gemini_emits_jargon(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rss_bytes = _sample_rss_xml(
        [
            ("Gold holds steady ahead of US data", "https://ex/1", "Bullion steady", ""),
            ("Silver and gold trade rangebound", "https://ex/2", "Precious metals calm", ""),
        ]
    )
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.content = rss_bytes
    monkeypatch.setattr(news_pipeline.requests, "get", lambda *a, **k: resp)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")

    bad_llm_json = json.dumps(
        {
            "india_stories": [
                {"candidate_id": 0, "impact_summary": "Gold variance may spike tomorrow.", "sentiment_label": "Neutral"},
            ],
            "global_stories": [
                {"candidate_id": 100, "impact_summary": "Prices steady.", "sentiment_label": "Neutral"},
            ],
            "surprise_shock_alert": None,
            "daily_news_takeaway": "GARCH volatility looks elevated.",
        }
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text=bad_llm_json)
    monkeypatch.setattr(news_pipeline.genai, "Client", lambda api_key: mock_client)

    out_path = tmp_path / "news.json"
    res = news_pipeline.run_news_pipeline(output_path=out_path)
    assert res["ai_summarized"] is False
    news_pipeline.validate_news_schema(res)


def test_weekly_audit_is_strictly_read_only_and_handles_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    constants_path = Path(__file__).resolve().parent.parent / "engine" / "config" / "constants.py"
    objectives_path = Path(__file__).resolve().parent.parent / "engine" / "config" / "objectives.yaml"
    const_hash_before = hashlib.sha256(constants_path.read_bytes()).hexdigest()
    obj_hash_before = hashlib.sha256(objectives_path.read_bytes()).hexdigest()

    # Build lightweight synthetic market_cache.parquet (600 trading days)
    rng = np.random.default_rng(7)
    n_days = 600
    dates = pd.bdate_range("2024-06-01", periods=n_days, tz="UTC")
    xau = 2400.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.009, size=n_days)))
    fx = 84.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.003, size=n_days)))
    fetched = pd.Timestamp("2026-12-14T00:00:00Z")

    rows = []
    for i, ts in enumerate(dates):
        for sym, src, val in (
            ("GC=F", "yfinance", xau[i]),
            ("INR=X", "yfinance", fx[i]),
            ("^VIX", "yfinance", 16.0 + rng.normal(0, 1.0)),
            ("GLD", "yfinance", xau[i] / 10.0),
            ("GDX", "yfinance", 35.0 + rng.normal(0, 0.5)),
            ("GOLDBEES.NS", "yfinance", 70.0 * (xau[i] / 2400.0)),
            ("SI=F", "yfinance", 30.0 + rng.normal(0, 0.4)),
            ("HG=F", "yfinance", 4.1 + rng.normal(0, 0.05)),
            ("DFII10", "fred", 1.8),
        ):
            rows.append(
                {
                    "timestamp": ts,
                    "symbol": sym,
                    "source": src,
                    "open": float(val * 0.999) if sym == "GC=F" else np.nan,
                    "high": float(val * 1.004) if sym == "GC=F" else np.nan,
                    "low": float(val * 0.996) if sym == "GC=F" else np.nan,
                    "close": float(val),
                    "volume": 1000.0,
                    "fetched_at": fetched,
                }
            )
    cache_path = tmp_path / "market_cache.parquet"
    pd.DataFrame(rows).to_parquet(cache_path, index=False)

    ledger_path = tmp_path / "ledger.jsonl"
    ledger_path.write_text("", encoding="utf-8")
    news_path = tmp_path / "news.json"
    news_path.write_text(
        json.dumps(
            {
                "daily_news_takeaway": "Steady gold session.",
                "surprise_shock_alert": None,
                "india": [],
                "global": [],
            }
        ),
        encoding="utf-8",
    )
    report_path = tmp_path / "weekly_audit.md"

    # Force Gemini API failure -> deterministic fallback must still write report cleanly
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("API down")
    monkeypatch.setattr(weekly_audit.genai, "Client", lambda api_key: mock_client)

    res = weekly_audit.run_weekly_audit(
        cache_path=cache_path,
        ledger_path=ledger_path,
        news_path=news_path,
        objectives_path=objectives_path,
        report_path=report_path,
        eval_days=60,
    )

    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "Single-Variable Scientific Ablation" in content
    assert "Read-Only" in content
    assert res["ai_used"] is False

    # Critical guardrail: constants.py and objectives.yaml must remain bit-for-bit untouched
    assert hashlib.sha256(constants_path.read_bytes()).hexdigest() == const_hash_before
    assert hashlib.sha256(objectives_path.read_bytes()).hexdigest() == obj_hash_before


def test_github_workflow_yaml_validity() -> None:
    root = Path(__file__).resolve().parent.parent
    update_wf = yaml.safe_load((root / ".github" / "workflows" / "update_forecast.yml").read_text())
    news_wf = yaml.safe_load((root / ".github" / "workflows" / "update_news.yml").read_text())
    retrain_wf = yaml.safe_load((root / ".github" / "workflows" / "retrain_weekly.yml").read_text())

    # Note PyYAML parses unquoted `on:` as boolean True key in YAML 1.1
    on_update = update_wf.get("on") or update_wf.get(True)
    on_news = news_wf.get("on") or news_wf.get(True)
    on_retrain = retrain_wf.get("on") or retrain_wf.get(True)

    update_crons = [item["cron"] for item in on_update["schedule"]]
    assert update_crons == [
        "0 3 * * *",
        "45 6 * * *",
        "45 11 * * *",
        "0 14 * * *",
        "35 18 * * *",
    ]
    assert "workflow_dispatch" in on_update
    assert on_news["schedule"][0]["cron"] == "15 1,5,9,13,17,21 * * *"
    assert "workflow_dispatch" in on_news
    assert on_retrain["schedule"][0]["cron"] == "27 2 * * 0"
    assert "workflow_dispatch" in on_retrain

    update_steps = update_wf["jobs"]["update-forecast"]["steps"]
    commit_step = next(s for s in update_steps if "Commit updated forecast data" in s.get("name", ""))
    for tracked_path in (
        "web/public/data/",
        "data/ledger.jsonl",
        "data/basis_state.json",
        "data/hourly_vol_profile.json",
    ):
        assert tracked_path in commit_step["run"]
    assert any(s.get("uses") == "actions/checkout@v7" for s in update_steps)
    assert any(
        s.get("uses") == "actions/setup-python@v7" and s.get("with", {}).get("python-version") == "3.13"
        for s in update_steps
    )
    retrain_steps = retrain_wf["jobs"]["weekly-audit"]["steps"]
    retrain_commit = next(s for s in retrain_steps if "Commit weekly audit report" in s.get("name", ""))
    assert "constants.py" not in retrain_commit["run"]
    assert "reports/weekly_audit.md" in retrain_commit["run"]
    assert any(s.get("uses") == "actions/checkout@v7" for s in retrain_steps)
    assert any(
        s.get("uses") == "actions/setup-python@v7" and s.get("with", {}).get("python-version") == "3.13"
        for s in retrain_steps
    )
