"""Daily India + Global gold news RSS ingestion and structured Gemini summarization."""

from __future__ import annotations

import argparse
import calendar
import difflib
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import feedparser
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.config.constants import DEFAULT_HTTP_TIMEOUT_SEC
from engine.run_pipeline import _assert_no_ui_jargon

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NEWS_PATH = PROJECT_ROOT / "web" / "public" / "data" / "news.json"
DEFAULT_GEMINI_NEWS_MODEL = "gemini-3.5-flash-lite"

ALLOWED_SENTIMENT_LABELS: tuple[str, ...] = ("May Push Up", "May Pull Down", "Neutral")

INDIA_RSS_FEEDS: tuple[tuple[str, str, bool], ...] = (
    (
        "Indian Finance & TV Desks",
        "https://news.google.com/rss/search?q=(%22gold+price%22+OR+%22gold+rate%22+OR+bullion+OR+MCX+OR+IBJA)+AND+(site:cnbctv18.com+OR+site:moneycontrol.com+OR+site:livemint.com+OR+site:business-standard.com+OR+site:ndtvprofit.com+OR+site:zeebiz.com+OR+site:abplive.com+OR+site:financialexpress.com)+when:2d&hl=en-IN&gl=IN&ceid=IN:en",
        True,
    ),
    (
        "Economic Times Commodities",
        "https://economictimes.indiatimes.com/markets/commodities/rssfeeds/1808152121.cms",
        True,  # filter to gold/precious-metal/rupee/RBI relevance
    ),
    (
        "Google News India",
        "https://news.google.com/rss/search?q=(%22gold+price+india%22+OR+%22MCX+gold%22+OR+IBJA+OR+%22gold+rate%22)+when:2d&hl=en-IN&gl=IN&ceid=IN:en",
        True,
    ),
)

GLOBAL_RSS_FEEDS: tuple[tuple[str, str, bool], ...] = (
    (
        "Investing.com",
        "https://news.google.com/rss/search?q=(%22gold+price%22+OR+XAU+OR+%22COMEX+gold%22+OR+bullion)+AND+site:investing.com+when:2d&hl=en-US&gl=US&ceid=US:en",
        True,
    ),
    (
        "Google News Global",
        "https://news.google.com/rss/search?q=(%22gold+price%22+OR+XAU/USD+OR+%22COMEX+gold%22+OR+%22Fed+gold%22)+when:2d&hl=en-US&gl=US&ceid=US:en",
        True,
    ),
    (
        "GoldSeek News",
        "https://news.goldseek.com/newsRSS.xml",
        True,
    ),
)

SOURCE_DISPLAY_ALIASES: dict[str, str] = {
    "investing.com": "Investing.com",
    "cnbctv18.com": "CNBC-TV18",
    "moneycontrol.com": "Moneycontrol",
    "livemint.com": "Livemint",
    "business-standard.com": "Business Standard",
    "ndtvprofit.com": "NDTV Profit",
    "zeebiz.com": "Zee Business",
    "news.abplive.com": "ABP Live",
    "abplive.com": "ABP Live",
    "financialexpress.com": "Financial Express",
    "economictimes.indiatimes.com": "The Economic Times",
}

GOLD_KEYWORDS = (
    "gold",
    "bullion",
    "xau",
    "mcx",
    "ibja",
    "sovereign gold",
    "jewel",
    "precious metal",
    "yellow metal",
)


@dataclass(frozen=True)
class RawNewsItem:
    """Normalized RSS candidate item."""

    region: Literal["india", "global"]
    headline: str
    source: str
    url: str
    published_at: str
    snippet: str


class ClassifiedStory(BaseModel):
    """Structured story output from Gemini following the Indian Gold Impact Rubric."""

    candidate_id: int = Field(description="Numeric ID of the input candidate story.")
    impact_summary: str = Field(
        description="One plain-English sentence (under 22 words) explaining what this means for Indian gold buyers."
    )
    sentiment_label: Literal["May Push Up", "May Pull Down", "Neutral"]


class NewsDigestLLMResponse(BaseModel):
    """Strict structured JSON schema for the single Gemini news call."""

    india_stories: list[ClassifiedStory] = Field(min_length=1, max_length=4)
    global_stories: list[ClassifiedStory] = Field(min_length=1, max_length=4)
    surprise_shock_alert: str | None = Field(
        default=None,
        description="Null unless there is an unexpected shock (war escalation, emergency Fed move, India duty surprise).",
    )
    daily_news_takeaway: str = Field(
        description="One plain-English sentence summarizing today's gold news drivers."
    )


def _clean_headline(title: str) -> str:
    text = re.sub(r"\s+", " ", title or "").strip()
    return text


def _is_clean_english_text(text: str) -> bool:
    """Reject non-Latin mirror aggregators (e.g. Arabic/Cyrillic rehosts) while allowing symbols."""
    if not text:
        return False
    allowed_punct = set("₹€£$%+-–—•·.,:;!?()'\"’‘“”/&|@# ")
    non_ascii_letters = sum(
        1 for ch in text if ord(ch) > 127 and ch not in allowed_punct
    )
    return non_ascii_letters <= 2


def _normalize_source_name(source: str) -> str:
    cleaned = re.sub(r"^www\.", "", (source or "").strip(), flags=re.IGNORECASE)
    alias = SOURCE_DISPLAY_ALIASES.get(cleaned.lower())
    return alias or cleaned


def _extract_source_from_google_title(title: str, default_source: str) -> tuple[str, str]:
    """Google News titles often end with ' - Publisher Name'."""
    if " - " in title:
        head, tail = title.rsplit(" - ", 1)
        if 2 <= len(tail.strip()) <= 45:
            return head.strip(), tail.strip()
    return title.strip(), default_source


def _normalize_title_for_dedup(title: str) -> str:
    base = re.sub(r"[^a-z0-9\s]", " ", title.lower())
    return re.sub(r"\s+", " ", base).strip()


def deduplicate_news_items(
    items: list[RawNewsItem],
    similarity_threshold: float = 0.72,
) -> list[RawNewsItem]:
    """Remove exact and near-duplicate headlines while preserving order."""
    kept: list[RawNewsItem] = []
    norm_kept: list[str] = []
    seen_urls: set[str] = set()

    for item in items:
        if item.url and item.url in seen_urls:
            continue
        norm = _normalize_title_for_dedup(item.headline)
        if not norm:
            continue
        is_dup = any(
            difflib.SequenceMatcher(None, norm, prev).ratio() >= similarity_threshold
            for prev in norm_kept
        )
        if is_dup:
            continue
        kept.append(item)
        norm_kept.append(norm)
        if item.url:
            seen_urls.add(item.url)
    return kept


def _parse_entry_datetime(entry: Any) -> datetime | None:
    parsed = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    if parsed is not None:
        try:
            ts = calendar.timegm(parsed)
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except Exception:
            return None
    return None


def fetch_rss_candidates(
    region: Literal["india", "global"],
    feeds: tuple[tuple[str, str, bool], ...],
    max_age_hours: int = 48,
    max_items: int = 12,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
    now_utc: datetime | None = None,
) -> list[RawNewsItem]:
    """Fetch, recency-filter, and deduplicate RSS entries for a region."""
    now = now_utc or datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=max_age_hours)
    client = session or requests
    raw_items: list[tuple[datetime, RawNewsItem]] = []

    for default_source, url, require_gold_kw in feeds:
        try:
            resp = client.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "Mozilla/5.0 (compatible; GoldForecastNewsBot/1.0)"},
            )
            resp.raise_for_status()
            parsed_feed = feedparser.parse(resp.content)
        except Exception as exc:
            logger.warning("Failed RSS fetch for %s (%s): %s", default_source, url, exc)
            continue

        for entry in getattr(parsed_feed, "entries", []):
            raw_title = _clean_headline(getattr(entry, "title", ""))
            if not raw_title:
                continue
            headline, extracted_source = _extract_source_from_google_title(raw_title, default_source)
            entry_source_obj = getattr(entry, "source", None)
            if isinstance(entry_source_obj, dict) and entry_source_obj.get("title"):
                source_name = _normalize_source_name(str(entry_source_obj["title"]))
            else:
                source_name = _normalize_source_name(extracted_source)

            if not (_is_clean_english_text(headline) and _is_clean_english_text(source_name)):
                continue
            try:
                _assert_no_ui_jargon({"headline": headline, "source": source_name})
            except ValueError:
                continue

            summary_raw = re.sub(r"<[^>]+>", " ", getattr(entry, "summary", "") or "")
            snippet = re.sub(r"\s+", " ", summary_raw).strip()[:240]

            if require_gold_kw:
                haystack = f"{headline} {snippet}".lower()
                if not any(kw in haystack for kw in GOLD_KEYWORDS):
                    continue

            pub_dt = _parse_entry_datetime(entry) or now
            if pub_dt < cutoff:
                continue

            link = str(getattr(entry, "link", "") or "").strip()
            raw_items.append(
                (
                    pub_dt,
                    RawNewsItem(
                        region=region,
                        headline=headline,
                        source=source_name,
                        url=link,
                        published_at=pub_dt.isoformat(),
                        snippet=snippet,
                    ),
                )
            )

    raw_items.sort(key=lambda pair: pair[0], reverse=True)
    deduped = deduplicate_news_items([item for _, item in raw_items])
    return deduped[:max_items]


def _build_news_prompt(india_items: list[RawNewsItem], global_items: list[RawNewsItem]) -> str:
    def _format_block(items: list[RawNewsItem], offset: int) -> str:
        lines = []
        for idx, item in enumerate(items, start=offset):
            lines.append(
                f"[{idx}] ({item.source} | {item.published_at}) {item.headline}"
                + (f" — {item.snippet}" if item.snippet else "")
            )
        return "\n".join(lines) if lines else "(No items)"

    india_block = _format_block(india_items, offset=0)
    global_block = _format_block(global_items, offset=100)

    return f"""You are a plain-English gold market editor for everyday Indian gold buyers.
Select the top 3 to 4 most relevant stories for India and the top 3 to 4 most relevant stories for Global gold markets from the candidates below.

STRICT INDIAN GOLD IMPACT RUBRIC:
- "May Push Up" (Bullish for Indian gold): Fed rate cuts or dovish signals, weaker INR (higher USD/INR), geopolitical conflict escalation, strong central-bank buying, Indian import-duty hikes, strong festive demand.
- "May Pull Down" (Bearish for Indian gold): Rising US real yields, stronger USD/DXY, hawkish Fed signals, Indian customs duty cuts, strong risk-on equity rotation.
- "Neutral": Mixed, routine, or low-impact commentary.

STYLE RULES (STRICT):
- Write in clear everyday English for Indian retail buyers.
- NEVER use technical/statistical jargon such as GARCH, Conformal, Quantile, Winkler, FHS, Log-Return, Std Dev, iNAV, Heteroskedasticity, Variance, Ablation, or EWMA.
- Set surprise_shock_alert to null unless there is a genuine unexpected shock (war escalation, emergency central bank move, or India duty surprise).
- Reference stories ONLY by their exact candidate_id integer.

INDIA CANDIDATES (use candidate_id 0..{max(0, len(india_items) - 1)}):
{india_block}

GLOBAL CANDIDATES (use candidate_id 100..{100 + max(0, len(global_items) - 1)}):
{global_block}
"""


def _fallback_story_dict(item: RawNewsItem) -> dict[str, Any]:
    return {
        "headline": item.headline,
        "source": item.source,
        "url": item.url,
        "published_at": item.published_at,
        "impact_summary": f"Update from {item.source}; watch global spot gold and rupee moves for impact.",
        "sentiment_label": "Neutral",
    }


def _summarize_with_gemini(
    india_items: list[RawNewsItem],
    global_items: list[RawNewsItem],
    api_key: str,
    model_name: str,
) -> dict[str, Any]:
    """Run 1 structured Gemini API call to classify and summarize news items."""
    client = genai.Client(api_key=api_key)
    prompt = _build_news_prompt(india_items, global_items)

    last_exc: Exception | None = None
    response = None
    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                    response_json_schema=NewsDigestLLMResponse.model_json_schema(),
                ),
            )
            break
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(1.5)
    if response is None:
        assert last_exc is not None
        raise last_exc

    parsed = NewsDigestLLMResponse.model_validate_json(response.text)

    id_map: dict[int, RawNewsItem] = {}
    for idx, item in enumerate(india_items):
        id_map[idx] = item
    for idx, item in enumerate(global_items, start=100):
        id_map[idx] = item

    def _resolve(stories: list[ClassifiedStory], fallback_pool: list[RawNewsItem]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        used_ids: set[int] = set()
        for st in stories:
            if st.candidate_id in used_ids or st.candidate_id not in id_map:
                continue
            src_item = id_map[st.candidate_id]
            used_ids.add(st.candidate_id)
            out.append(
                {
                    "headline": src_item.headline,
                    "source": src_item.source,
                    "url": src_item.url,
                    "published_at": src_item.published_at,
                    "impact_summary": st.impact_summary.strip(),
                    "sentiment_label": st.sentiment_label,
                }
            )
        # Ensure 3-4 items when enough candidates exist
        for item in fallback_pool:
            if len(out) >= 4:
                break
            if all(existing["headline"] != item.headline for existing in out) and len(out) < 3:
                out.append(_fallback_story_dict(item))
        return out[:4]

    result = {
        "india": _resolve(parsed.india_stories, india_items),
        "global": _resolve(parsed.global_stories, global_items),
        "surprise_shock_alert": parsed.surprise_shock_alert,
        "daily_news_takeaway": parsed.daily_news_takeaway.strip(),
        "ai_summarized": True,
        "model_used": model_name,
    }
    _assert_no_ui_jargon(
        {
            "surprise_shock_alert": result["surprise_shock_alert"],
            "daily_news_takeaway": result["daily_news_takeaway"],
            "india": [
                {"headline": s["headline"], "impact_summary": s["impact_summary"]}
                for s in result["india"]
            ],
            "global": [
                {"headline": s["headline"], "impact_summary": s["impact_summary"]}
                for s in result["global"]
            ],
        }
    )
    return result


def validate_news_schema(payload: dict[str, Any]) -> None:
    """Validate news.json structure, sentiment labels, and zero UI jargon."""
    required_top = {
        "schema_version",
        "generated_at_utc",
        "surprise_shock_alert",
        "daily_news_takeaway",
        "india",
        "global",
        "ai_summarized",
    }
    missing = required_top - set(payload.keys())
    if missing:
        raise ValueError(f"news.json missing required keys: {sorted(missing)}")

    for region in ("india", "global"):
        stories = payload[region]
        if not isinstance(stories, list) or len(stories) > 4:
            raise ValueError(f"news.json[{region}] must be a list of at most 4 items")
        for story in stories:
            for key in ("headline", "source", "url", "published_at", "impact_summary", "sentiment_label"):
                if key not in story:
                    raise ValueError(f"Story in {region} missing key {key!r}")
            if story["sentiment_label"] not in ALLOWED_SENTIMENT_LABELS:
                raise ValueError(f"Invalid sentiment_label: {story['sentiment_label']!r}")

    _assert_no_ui_jargon(
        {
            "surprise_shock_alert": payload["surprise_shock_alert"],
            "daily_news_takeaway": payload["daily_news_takeaway"],
            "india": [
                {
                    "headline": s["headline"],
                    "source": s["source"],
                    "impact_summary": s["impact_summary"],
                    "sentiment_label": s["sentiment_label"],
                }
                for s in payload["india"]
            ],
            "global": [
                {
                    "headline": s["headline"],
                    "source": s["source"],
                    "impact_summary": s["impact_summary"],
                    "sentiment_label": s["sentiment_label"],
                }
                for s in payload["global"]
            ],
        }
    )


def run_news_pipeline(
    output_path: Path = DEFAULT_NEWS_PATH,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch India + Global gold RSS feeds, summarize via Gemini (with fallback), emit news.json."""
    now_utc = datetime.now(timezone.utc)

    india_items = fetch_rss_candidates("india", INDIA_RSS_FEEDS, max_age_hours=24, timeout=timeout, session=session)
    if len(india_items) < 3:
        india_items = fetch_rss_candidates("india", INDIA_RSS_FEEDS, max_age_hours=48, timeout=timeout, session=session)
    if len(india_items) < 3:
        india_items = fetch_rss_candidates("india", INDIA_RSS_FEEDS, max_age_hours=96, timeout=timeout, session=session)

    global_items = fetch_rss_candidates("global", GLOBAL_RSS_FEEDS, max_age_hours=24, timeout=timeout, session=session)
    if len(global_items) < 3:
        global_items = fetch_rss_candidates("global", GLOBAL_RSS_FEEDS, max_age_hours=48, timeout=timeout, session=session)
    if len(global_items) < 3:
        global_items = fetch_rss_candidates("global", GLOBAL_RSS_FEEDS, max_age_hours=96, timeout=timeout, session=session)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_NEWS_MODEL", DEFAULT_GEMINI_NEWS_MODEL).strip() or DEFAULT_GEMINI_NEWS_MODEL

    summarized: dict[str, Any] | None = None
    if api_key and (india_items or global_items):
        try:
            summarized = _summarize_with_gemini(india_items, global_items, api_key=api_key, model_name=model_name)
        except Exception as exc:
            logger.warning("Gemini news summarization failed (%s); using raw RSS fallback", exc)

    if summarized is None:
        summarized = {
            "india": [_fallback_story_dict(it) for it in india_items[:4]],
            "global": [_fallback_story_dict(it) for it in global_items[:4]],
            "surprise_shock_alert": None,
            "daily_news_takeaway": (
                "Latest India and global gold headlines are listed below; watch US dollar moves "
                "and rupee rates for near-term price direction."
            ),
            "ai_summarized": False,
            "model_used": None,
        }

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": now_utc.isoformat(),
        "ai_summarized": summarized["ai_summarized"],
        "surprise_shock_alert": summarized["surprise_shock_alert"],
        "daily_news_takeaway": summarized["daily_news_takeaway"],
        "india": summarized["india"],
        "global": summarized["global"],
    }

    validate_news_schema(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    import json

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily India & Global gold news pipeline")
    parser.add_argument("--output", type=Path, default=DEFAULT_NEWS_PATH)
    args = parser.parse_args()
    res = run_news_pipeline(output_path=args.output)
    print(
        f"News pipeline complete: {len(res['india'])} India + {len(res['global'])} Global stories "
        f"(ai_summarized={res['ai_summarized']})."
    )


if __name__ == "__main__":
    main()
