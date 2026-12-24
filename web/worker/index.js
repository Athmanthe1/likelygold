/**
 * Lightweight Cloudflare Worker edge endpoint (<10ms CPU).
 * - GET  /api/live-rate          : Live Indian gold parity rates (180s edge cache)
 * - GET  /api/live-news          : Fresh RSS gold headlines when static news.json > 5h old + throttled GH dispatch
 * - POST /api/trigger-automation : Password-protected manual news refresh + GitHub Actions dispatch
 * - scheduled()                  : Exact-minute Cron Trigger dispatching GitHub Actions
 */

const TROY_OUNCE_IN_GRAMS = 31.1035;
const IMPORT_DUTY_RATE = 0.15;
const GST_RATE = 0.03;
const PURITY_FACTORS = {
  "24K": 1.0,
  "22K": 0.916,
  "18K": 0.75,
};
const GRAMS_PER_UNIT = {
  "10g": 10.0,
  "1g": 1.0,
};

const EDGE_CACHE_TTL_SECONDS = 180;
const NEWS_CACHE_TTL_SECONDS = 1800; // 30 minutes
const DISPATCH_COOLDOWN_SECONDS = 3600; // 1 hour guard against visitor bursts

const INDIA_ET_RSS_URL =
  "https://economictimes.indiatimes.com/markets/commodities/rssfeeds/1808152121.cms";
const INDIA_LIVEMINT_RSS_URL = "https://www.livemint.com/rss/markets";
const INDIA_FALLBACK_RSS_URL =
  "https://news.google.com/rss/search?q=(%22gold+price+india%22+OR+%22MCX+gold%22+OR+IBJA+OR+%22gold+rate%22)+when:2d&hl=en-IN&gl=IN&ceid=IN:en";
const GLOBAL_FXSTREET_RSS_URL = "https://www.fxstreet.com/rss/news";
const GLOBAL_GOLDSEEK_RSS_URL = "https://news.goldseek.com/newsRSS.xml";
const GLOBAL_FALLBACK_RSS_URL =
  "https://news.google.com/rss/search?q=(%22gold+price%22+OR+XAU/USD+OR+%22COMEX+gold%22)+when:2d&hl=en-US&gl=US&ceid=US:en";

const GOLD_KEYWORDS = ["gold", "bullion", "xau", "mcx", "ibja", "precious metal", "yellow metal"];
const BULLISH_HINTS = ["rise", "rises", "surge", "jump", "rebound", "rally", "gain", "climb", "higher", "cut", "weak dollar", "weak rupee"];
const BEARISH_HINTS = ["fall", "falls", "drop", "slip", "slump", "dip", "slide", "lower", "rate hike", "strong dollar", "strong rupee"];

const SOURCE_ALIASES = {
  "investing.com": "Investing.com",
  "cnbctv18.com": "CNBC TV18",
  "moneycontrol.com": "Moneycontrol",
  "livemint.com": "Livemint",
  "business-standard.com": "Business Standard",
  "ndtvprofit.com": "NDTV Profit",
  "zeebiz.com": "Zee Business",
  "abplive.com": "ABP Live",
  "financialexpress.com": "Financial Express",
  "economictimes.indiatimes.com": "The Economic Times",
};

function round2(num) {
  return Math.round(num * 100) / 100;
}

export function calculateRateTable(xauUsd, usdInr, localSpread = 0) {
  const base10g24k = (xauUsd / TROY_OUNCE_IN_GRAMS) * 10.0 * usdInr;
  const preGst10g24k = base10g24k * (1.0 + IMPORT_DUTY_RATE) + localSpread;

  const rates = { with_gst: {}, without_gst: {} };
  for (const [gstKey, applyGst] of [
    ["with_gst", true],
    ["without_gst", false],
  ]) {
    for (const [purity, factor] of Object.entries(PURITY_FACTORS)) {
      rates[gstKey][purity] = {};
      for (const [unit, grams] of Object.entries(GRAMS_PER_UNIT)) {
        const scaled = preGst10g24k * factor * (grams / 10.0);
        rates[gstKey][purity][unit] = round2(applyGst ? scaled * (1.0 + GST_RATE) : scaled);
      }
    }
  }
  return rates;
}

export function isUtcWeekendMarketClosed(nowDate = new Date()) {
  const utcDay = nowDate.getUTCDay();
  const utcHour = nowDate.getUTCHours();
  return (utcDay === 5 && utcHour >= 21) || utcDay === 6 || (utcDay === 0 && utcHour < 22);
}

export function getIntradayVolMultiplier(horizon1d, nowDate = new Date()) {
  const mults = horizon1d?.remaining_vol_multiplier_by_utc_hour;
  if (!Array.isArray(mults) || mults.length !== 24 || Number.isNaN(nowDate.getTime())) {
    return 1.0;
  }
  if (isUtcWeekendMarketClosed(nowDate)) {
    const wk = horizon1d?.weekend_multiplier;
    return typeof wk === "number" && Number.isFinite(wk) ? wk : 1.0;
  }
  const utcHour = nowDate.getUTCHours();
  const utcMinute = nowDate.getUTCMinutes();
  const curRaw = Number(mults[utcHour]);
  if (!Number.isFinite(curRaw)) {
    return 1.0;
  }
  // Skip linear interpolation across the 06:20 UTC (AM fix) and 11:20 UTC (PM fix) reset boundaries
  const crossesFixBoundary = utcHour === 6 || utcHour === 11;
  let interp = curRaw;
  if (!crossesFixBoundary) {
    const nextRaw = Number(mults[(utcHour + 1) % 24]);
    if (Number.isFinite(nextRaw)) {
      const frac = utcMinute / 60;
      interp = curRaw * (1 - frac) + nextRaw * frac;
    }
  }
  return Math.max(0.22, Math.min(1.0, interp));
}

export function reanchorHorizon1dForLiveRate(horizon1d, rates, nowDate = new Date()) {
  const mult = getIntradayVolMultiplier(horizon1d, nowDate);
  const bp = horizon1d.bands_pct;
  const med = bp.median;
  const round6 = (v) => Math.round(v * 1000000) / 1000000;
  const scaledBandsPct =
    Math.abs(mult - 1.0) < 1e-9
      ? bp
      : {
          safe_low: round6(med + (bp.safe_low - med) * mult),
          likely_low: round6(med + (bp.likely_low - med) * mult),
          ...(typeof bp.core_low === "number"
            ? { core_low: round6(med + (bp.core_low - med) * mult) }
            : {}),
          median: med,
          ...(typeof bp.core_high === "number"
            ? { core_high: round6(med + (bp.core_high - med) * mult) }
            : {}),
          likely_high: round6(med + (bp.likely_high - med) * mult),
          safe_high: round6(med + (bp.safe_high - med) * mult),
        };

  const cdf = Array.isArray(horizon1d.cdf_101) ? horizon1d.cdf_101 : [];
  const midIdx = Math.floor((cdf.length - 1) / 2);
  const cdfMed = cdf[midIdx] ?? med;
  const scaledCdf =
    Math.abs(mult - 1.0) < 1e-9 || cdf.length === 0
      ? cdf
      : cdf.map((v) => round6(cdfMed + (v - cdfMed) * mult));

  const priceBands = { with_gst: {}, without_gst: {} };
  for (const tax of ["with_gst", "without_gst"]) {
    for (const purity of Object.keys(PURITY_FACTORS)) {
      priceBands[tax][purity] = {};
      for (const unit of Object.keys(GRAMS_PER_UNIT)) {
        const anchor = rates[tax][purity][unit];
        priceBands[tax][purity][unit] = {
          safe_low: round2(anchor * (1 + scaledBandsPct.safe_low)),
          likely_low: round2(anchor * (1 + scaledBandsPct.likely_low)),
          ...(typeof scaledBandsPct.core_low === "number"
            ? { core_low: round2(anchor * (1 + scaledBandsPct.core_low)) }
            : {}),
          median: round2(anchor * (1 + scaledBandsPct.median)),
          ...(typeof scaledBandsPct.core_high === "number"
            ? { core_high: round2(anchor * (1 + scaledBandsPct.core_high)) }
            : {}),
          likely_high: round2(anchor * (1 + scaledBandsPct.likely_high)),
          safe_high: round2(anchor * (1 + scaledBandsPct.safe_high)),
        };
      }
    }
  }

  return {
    ...horizon1d,
    intraday_multiplier: mult,
    bands_pct: scaledBandsPct,
    cdf_101: scaledCdf,
    price_bands: priceBands,
  };
}

function decodeXmlEntities(text) {
  return String(text || "")
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, "$1")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&#8377;|&#x20b9;/gi, "₹")
    .replace(/<[^>]+>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function isCleanEnglish(text) {
  if (!text) return false;
  let nonAscii = 0;
  for (const ch of text) {
    const code = ch.charCodeAt(0);
    if (code > 127 && !"₹€£$%+-–—•·.,:;!?()'\"’‘“”/&|@# ".includes(ch)) {
      nonAscii += 1;
    }
  }
  return nonAscii <= 2;
}

function normalizeSourceName(rawSource) {
  const cleaned = String(rawSource || "")
    .trim()
    .replace(/^www\./i, "");
  return SOURCE_ALIASES[cleaned.toLowerCase()] || cleaned || "Market Wire";
}

function inferSentiment(headline) {
  const lower = headline.toLowerCase();
  const hasBull = BULLISH_HINTS.some((w) => lower.includes(w));
  const hasBear = BEARISH_HINTS.some((w) => lower.includes(w));
  if (hasBull && !hasBear) return "May Push Up";
  if (hasBear && !hasBull) return "May Pull Down";
  return "Neutral";
}

export function parseRssItems(xmlText, defaultSource = "Market Wire", maxItems = 4) {
  const items = [];
  const seen = new Set();
  const itemMatches = String(xmlText || "").matchAll(/<item\b[^>]*>([\s\S]*?)<\/item>/gi);

  for (const match of itemMatches) {
    if (items.length >= maxItems) break;
    const block = match[1];
    const titleMatch = block.match(/<title\b[^>]*>([\s\S]*?)<\/title>/i);
    const linkMatch = block.match(/<link\b[^>]*>([\s\S]*?)<\/link>/i);
    const pubMatch = block.match(/<pubDate\b[^>]*>([\s\S]*?)<\/pubDate>/i);
    const srcMatch = block.match(/<source\b[^>]*>([\s\S]*?)<\/source>/i);

    const rawTitle = decodeXmlEntities(titleMatch?.[1] || "");
    if (!rawTitle) continue;

    let headline = rawTitle;
    let extractedSource = defaultSource;
    const dashIdx = rawTitle.lastIndexOf(" - ");
    if (dashIdx > 8) {
      const tail = rawTitle.slice(dashIdx + 3).trim();
      if (tail.length >= 2 && tail.length <= 45) {
        headline = rawTitle.slice(0, dashIdx).trim();
        extractedSource = tail;
      }
    }

    const source = normalizeSourceName(decodeXmlEntities(srcMatch?.[1] || "") || extractedSource);
    if (!isCleanEnglish(headline) || !isCleanEnglish(source)) continue;

    const lowerHeadline = headline.toLowerCase();
    if (!GOLD_KEYWORDS.some((kw) => lowerHeadline.includes(kw))) continue;

    const normKey = lowerHeadline.replace(/[^a-z0-9]/g, "").slice(0, 48);
    if (!normKey || seen.has(normKey)) continue;
    seen.add(normKey);

    const pubDateRaw = decodeXmlEntities(pubMatch?.[1] || "");
    const parsedDate = pubDateRaw ? new Date(pubDateRaw) : new Date();
    const publishedAt = Number.isNaN(parsedDate.getTime())
      ? new Date().toISOString()
      : parsedDate.toISOString();

    const url = decodeXmlEntities(linkMatch?.[1] || "");
    const sentiment = inferSentiment(headline);

    items.push({
      headline,
      source,
      url,
      published_at: publishedAt,
      impact_summary: `Live headline from ${source}; watch global spot gold and rupee moves for near-term impact.`,
      sentiment_label: sentiment,
    });
  }

  return items;
}

function constantTimeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  const maxLen = Math.max(a.length, b.length);
  let diff = a.length ^ b.length;
  for (let i = 0; i < maxLen; i++) {
    const ca = i < a.length ? a.charCodeAt(i) : 0;
    const cb = i < b.length ? b.charCodeAt(i) : 0;
    diff |= ca ^ cb;
  }
  return diff === 0;
}

async function fetchJsonWithTimeout(url, timeoutMs = 4500) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      signal: controller.signal,
      headers: { "User-Agent": "LikelyGoldEdgeWorker/1.0" },
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    return await resp.json();
  } finally {
    clearTimeout(timer);
  }
}

async function fetchTextWithTimeout(url, timeoutMs = 4500) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      signal: controller.signal,
      headers: { "User-Agent": "Mozilla/5.0 (compatible; LikelyGoldEdgeBot/1.0)" },
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    return await resp.text();
  } finally {
    clearTimeout(timer);
  }
}

async function buildLiveNewsPayload() {
  const [etRes, mintRes, fxRes, gsRes] = await Promise.allSettled([
    fetchTextWithTimeout(INDIA_ET_RSS_URL),
    fetchTextWithTimeout(INDIA_LIVEMINT_RSS_URL),
    fetchTextWithTimeout(GLOBAL_FXSTREET_RSS_URL),
    fetchTextWithTimeout(GLOBAL_GOLDSEEK_RSS_URL),
  ]);

  const indiaRaw = [
    ...(etRes.status === "fulfilled" ? parseRssItems(etRes.value, "The Economic Times", 4) : []),
    ...(mintRes.status === "fulfilled" ? parseRssItems(mintRes.value, "Livemint", 4) : []),
  ];
  const globalRaw = [
    ...(fxRes.status === "fulfilled" ? parseRssItems(fxRes.value, "FXStreet", 4) : []),
    ...(gsRes.status === "fulfilled" ? parseRssItems(gsRes.value, "GoldSeek", 4) : []),
  ];

  // Fallback to Google News RSS only if direct publisher feeds yielded < 3 items
  if (indiaRaw.length < 3) {
    try {
      const gIn = await fetchTextWithTimeout(INDIA_FALLBACK_RSS_URL);
      indiaRaw.push(...parseRssItems(gIn, "India Markets", 4));
    } catch {
      // Ignore fallback failure
    }
  }
  if (globalRaw.length < 3) {
    try {
      const gGl = await fetchTextWithTimeout(GLOBAL_FALLBACK_RSS_URL);
      globalRaw.push(...parseRssItems(gGl, "Global Markets", 4));
    } catch {
      // Ignore fallback failure
    }
  }

  const dedupAndSort = (arr) => {
    const sorted = [...arr].sort(
      (a, b) => new Date(b.published_at).getTime() - new Date(a.published_at).getTime()
    );
    const out = [];
    const keys = new Set();
    for (const item of sorted) {
      const k = item.headline.toLowerCase().replace(/[^a-z0-9]/g, "").slice(0, 44);
      if (k && !keys.has(k)) {
        keys.add(k);
        out.push(item);
      }
      if (out.length >= 4) break;
    }
    return out;
  };

  return {
    schema_version: "1.0",
    generated_at_utc: new Date().toISOString(),
    ai_summarized: false,
    surprise_shock_alert: null,
    daily_news_takeaway:
      "Live India and global gold headlines refreshed at the edge; full forecast & AI digest sync runs shortly.",
    india: dedupAndSort(indiaRaw),
    global: dedupAndSort(globalRaw),
  };
}

async function dispatchGithubWorkflow(env, workflowFile = "update_news.yml") {
  const token = env?.GITHUB_DISPATCH_TOKEN;
  if (!token) {
    return false;
  }
  const repo = env?.GITHUB_REPO || "Athmanthe1/likelygold";
  const resp = await fetch(
    `https://api.github.com/repos/${repo}/actions/workflows/${workflowFile}/dispatches`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "LikelyGoldEdgeCron/1.0",
        "X-GitHub-Api-Version": "2022-11-28",
      },
      body: JSON.stringify({ ref: "main" }),
    }
  );
  if (!resp.ok) {
    throw new Error(`GitHub dispatch (${workflowFile}) failed: HTTP ${resp.status}`);
  }
  return true;
}

async function maybeTriggerStaleGithubDispatch(env, cache, ctx) {
  if (!env?.GITHUB_DISPATCH_TOKEN) return false;
  const cooldownKey = new Request("https://edge-cache.internal/api/dispatch-cooldown", { method: "GET" });
  if (cache) {
    const hit = await cache.match(cooldownKey);
    if (hit) return false;
  }

  const run = async () => {
    try {
      const ok = await dispatchGithubWorkflow(env, "update_news.yml");
      if (ok && cache) {
        await cache.put(
          cooldownKey,
          new Response("1", { headers: { "Cache-Control": `public, max-age=${DISPATCH_COOLDOWN_SECONDS}` } })
        );
      }
    } catch {
      // Non-fatal background dispatch failure
    }
  };

  if (ctx?.waitUntil) {
    ctx.waitUntil(run());
    return true;
  }
  await run();
  return true;
}

const PYTH_XAU_ID = "765d2ba906dbc32ca17cc11f5310a89e9ee1f6420508c63861f2f8ba4ee34bb2";
const PYTH_USD_INR_ID = "0ac0f9a2886fc2dd708bc66cc2cea359052ce89d324f45d95fadbc6c4fcf1809";
const PYTH_HERMES_URL = `https://hermes.pyth.network/v2/updates/price/latest?ids[]=0x${PYTH_XAU_ID}&ids[]=0x${PYTH_USD_INR_ID}`;
const SWISSQUOTE_XAU_URL = "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD";

async function fetchPythQuotes() {
  const out = { xau: null, fx: null };
  try {
    const data = await fetchJsonWithTimeout(PYTH_HERMES_URL, 3000);
    const parsed = Array.isArray(data?.parsed) ? data.parsed : [];
    const nowSec = Math.floor(Date.now() / 1000);
    for (const item of parsed) {
      const id = String(item?.id || "").toLowerCase().replace(/^0x/, "");
      const rawP = Number(item?.price?.price);
      const expo = Number(item?.price?.expo);
      const pubTime = Number(item?.price?.publish_time || 0);
      if (!Number.isFinite(rawP) || !Number.isFinite(expo)) continue;
      if (pubTime > 0 && nowSec - pubTime > 86400 * 3) continue;
      const val = rawP * 10 ** expo;
      if (!Number.isFinite(val) || val <= 0) continue;
      if (id === PYTH_XAU_ID) out.xau = val;
      if (id === PYTH_USD_INR_ID) out.fx = val;
    }
  } catch {
    // Ignore Pyth error/401 and fall through cleanly
  }
  return out;
}

async function fetchSpotGold(env, pythXau = null) {
  if (Number.isFinite(pythXau) && pythXau > 0) {
    return { price: pythXau, source: "pyth" };
  }

  try {
    const data = await fetchJsonWithTimeout("https://api.gold-api.com/price/XAU", 4000);
    const price = Number(data?.price);
    if (Number.isFinite(price) && price > 0) {
      return { price, source: "gold-api" };
    }
  } catch {
    // Fall through to Swissquote
  }

  try {
    const sq = await fetchJsonWithTimeout(SWISSQUOTE_XAU_URL, 4000);
    const profiles = Array.isArray(sq) && sq[0]?.spreadProfilePrices ? sq[0].spreadProfilePrices : [];
    const chosen =
      profiles.find((p) => String(p?.spreadProfile || "").toLowerCase() === "standard") ||
      profiles.find((p) => String(p?.spreadProfile || "").toLowerCase() === "prime") ||
      profiles[0];
    if (chosen) {
      const mid = 0.5 * (Number(chosen.bid) + Number(chosen.ask));
      if (Number.isFinite(mid) && mid > 0) {
        return { price: mid, source: "swissquote" };
      }
    }
  } catch {
    // Fall through to Twelve Data
  }

  if (env?.TWELVE_DATA_API_KEY) {
    const url = `https://api.twelvedata.com/price?symbol=XAU/USD&apikey=${encodeURIComponent(env.TWELVE_DATA_API_KEY)}`;
    const data = await fetchJsonWithTimeout(url);
    const price = Number(data?.price);
    if (Number.isFinite(price) && price > 0) {
      return { price, source: "twelvedata" };
    }
  }

  throw new Error("Unable to fetch live XAU/USD");
}

async function fetchUsdInr(env, pythFx = null) {
  if (Number.isFinite(pythFx) && pythFx > 0) {
    return { rate: pythFx, source: "pyth" };
  }

  if (env?.TWELVE_DATA_API_KEY) {
    try {
      const url = `https://api.twelvedata.com/price?symbol=USD/INR&apikey=${encodeURIComponent(env.TWELVE_DATA_API_KEY)}`;
      const data = await fetchJsonWithTimeout(url);
      const rate = Number(data?.price);
      if (Number.isFinite(rate) && rate > 0) {
        return { rate, source: "twelvedata" };
      }
    } catch {
      // Fall through to Frankfurter
    }
  }

  try {
    const v2 = await fetchJsonWithTimeout("https://api.frankfurter.dev/v2/rate/usd/inr");
    const rate = Number(v2?.rate);
    if (Number.isFinite(rate) && rate > 0) {
      return { rate, source: "frankfurter" };
    }
  } catch {
    // Try legacy v1 endpoint
  }

  const v1 = await fetchJsonWithTimeout("https://api.frankfurter.dev/v1/latest?base=USD&symbols=INR");
  const rate = Number(v1?.rates?.INR);
  if (Number.isFinite(rate) && rate > 0) {
    return { rate, source: "frankfurter" };
  }

  throw new Error("Unable to fetch live USD/INR");
}

const WEEKEND_PULSE_URL = "https://data-api.binance.vision/api/v3/ticker/24hr?symbol=PAXGUSDT";
const WEEKEND_PULSE_CACHE_TTL_SECONDS = 300;

async function fetchWeekendPulse(cache, ctx) {
  const pulseCacheKey = new Request("https://edge-cache.internal/api/weekend-pulse", { method: "GET" });
  if (cache) {
    try {
      const hit = await cache.match(pulseCacheKey);
      if (hit) {
        return await hit.json();
      }
    } catch {
      // Ignore cache match errors
    }
  }

  try {
    const data = await fetchJsonWithTimeout(WEEKEND_PULSE_URL, 2500);
    const lastPrice = Number(data?.lastPrice);
    const pctChange = Number(data?.priceChangePercent);
    if (!Number.isFinite(lastPrice) || lastPrice <= 0 || !Number.isFinite(pctChange)) {
      return null;
    }
    const status = pctChange >= 1.2 ? "surge" : pctChange <= -1.2 ? "drop" : "quiet";
    const pulse = {
      change_pct_24h: round2(pctChange),
      status,
    };
    if (cache && ctx?.waitUntil) {
      ctx.waitUntil(
        cache.put(
          pulseCacheKey,
          new Response(JSON.stringify(pulse), {
            headers: {
              "Content-Type": "application/json; charset=utf-8",
              "Cache-Control": `public, max-age=${WEEKEND_PULSE_CACHE_TTL_SECONDS}`,
            },
          })
        )
      );
    }
    return pulse;
  } catch {
    return null;
  }
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const cache = typeof caches !== "undefined" ? caches.default : null;

    if (url.pathname === "/api/live-rate" && request.method === "GET") {
      const cacheKey = new Request("https://edge-cache.internal/api/live-rate", { method: "GET" });
      if (cache) {
        const cached = await cache.match(cacheKey);
        if (cached) return cached;
      }

      try {
        const pyth = await fetchPythQuotes();
        const nowDate = new Date();
        const weekendClosed = isUtcWeekendMarketClosed(nowDate);
        const [spot, fx, weekendPulse] = await Promise.all([
          fetchSpotGold(env, pyth.xau),
          fetchUsdInr(env, pyth.fx),
          weekendClosed ? fetchWeekendPulse(cache, ctx) : Promise.resolve(null),
        ]);
        const payload = {
          xau_usd: round2(spot.price),
          xau_source: spot.source,
          usd_inr: Math.round(fx.rate * 10000) / 10000,
          fx_source: fx.source,
          updated_at_utc: nowDate.toISOString(),
          intraday_utc_hour: nowDate.getUTCHours(),
          weekend_closure: weekendClosed,
          weekend_pulse: weekendPulse,
          rates: calculateRateTable(spot.price, fx.rate),
        };

        const response = new Response(JSON.stringify(payload), {
          status: 200,
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": `public, max-age=${EDGE_CACHE_TTL_SECONDS}`,
          },
        });

        if (cache && ctx?.waitUntil) {
          ctx.waitUntil(cache.put(cacheKey, response.clone()));
        }
        return response;
      } catch (err) {
        return new Response(
          JSON.stringify({ error: "Live rate temporarily unavailable", detail: String(err) }),
          { status: 503, headers: { "Content-Type": "application/json; charset=utf-8" } }
        );
      }
    }

    if (url.pathname === "/api/live-news" && request.method === "GET") {
      const cacheKey = new Request("https://edge-cache.internal/api/live-news-v2", { method: "GET" });
      const wantsAutoTrigger = url.searchParams.get("trigger") === "1";

      if (wantsAutoTrigger) {
        await maybeTriggerStaleGithubDispatch(env, cache, ctx);
      }

      if (cache) {
        const cached = await cache.match(cacheKey);
        if (cached) return cached;
      }

      try {
        const newsPayload = await buildLiveNewsPayload();
        const hasStories = newsPayload.india.length > 0 || newsPayload.global.length > 0;
        const response = new Response(JSON.stringify(newsPayload), {
          status: 200,
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": hasStories
              ? `public, max-age=${NEWS_CACHE_TTL_SECONDS}`
              : "no-store",
          },
        });
        if (hasStories && cache && ctx?.waitUntil) {
          ctx.waitUntil(cache.put(cacheKey, response.clone()));
        }
        return response;
      } catch (err) {
        return new Response(
          JSON.stringify({ error: "Live news temporarily unavailable", detail: String(err) }),
          { status: 503, headers: { "Content-Type": "application/json; charset=utf-8" } }
        );
      }
    }

    if (url.pathname === "/api/trigger-automation" && request.method === "POST") {
      const expectedPassword = env?.ADMIN_REFRESH_PASSWORD;
      if (!expectedPassword) {
        return new Response(
          JSON.stringify({
            ok: false,
            error: "Manual refresh password is not configured on Cloudflare Worker Secrets yet.",
          }),
          { status: 503, headers: { "Content-Type": "application/json; charset=utf-8" } }
        );
      }

      let body = {};
      try {
        body = await request.json();
      } catch {
        return new Response(
          JSON.stringify({ ok: false, error: "Invalid JSON body." }),
          { status: 400, headers: { "Content-Type": "application/json; charset=utf-8" } }
        );
      }

      const provided = typeof body?.password === "string" ? body.password : "";
      if (!provided || !constantTimeEqual(provided, expectedPassword)) {
        return new Response(
          JSON.stringify({ ok: false, error: "Incorrect password." }),
          { status: 401, headers: { "Content-Type": "application/json; charset=utf-8" } }
        );
      }

      try {
        const target =
          body?.target === "forecast" || body?.target === "all" ? body.target : "news";

        let freshNews = null;
        if (target === "news" || target === "all") {
          freshNews = await buildLiveNewsPayload();
          if (cache && ctx?.waitUntil && (freshNews.india.length > 0 || freshNews.global.length > 0)) {
            const newsCacheKey = new Request("https://edge-cache.internal/api/live-news-v2", { method: "GET" });
            ctx.waitUntil(
              cache.put(
                newsCacheKey,
                new Response(JSON.stringify(freshNews), {
                  status: 200,
                  headers: {
                    "Content-Type": "application/json; charset=utf-8",
                    "Cache-Control": `public, max-age=${NEWS_CACHE_TTL_SECONDS}`,
                  },
                })
              )
            );
          }
        }

        let githubTriggered = false;
        let githubNote =
          target === "forecast"
            ? "Add GITHUB_DISPATCH_TOKEN secret in Cloudflare to trigger the Forecast GitHub workflow."
            : "Live news refreshed now. Add GITHUB_DISPATCH_TOKEN secret in Cloudflare to also trigger AI digest sync.";

        if (env?.GITHUB_DISPATCH_TOKEN) {
          if (target === "news") {
            githubTriggered = await dispatchGithubWorkflow(env, "update_news.yml");
            githubNote =
              "Live news refreshed immediately & AI news workflow triggered (full digest updates in ~1–2 min).";
          } else if (target === "forecast") {
            githubTriggered = await dispatchGithubWorkflow(env, "update_forecast.yml");
            githubNote =
              "Gold Forecast & Accuracy workflow triggered (updates in ~2–3 min).";
          } else {
            const [newsOk, forecastOk] = await Promise.all([
              dispatchGithubWorkflow(env, "update_news.yml"),
              dispatchGithubWorkflow(env, "update_forecast.yml"),
            ]);
            githubTriggered = newsOk || forecastOk;
            githubNote =
              "Live news refreshed & both News and Forecast workflows triggered (updates in ~2–3 min).";
          }
        }

        return new Response(
          JSON.stringify({
            ok: true,
            target,
            github_triggered: githubTriggered,
            message: githubNote,
            ...(freshNews ? { news: freshNews } : {}),
          }),
          { status: 200, headers: { "Content-Type": "application/json; charset=utf-8" } }
        );
      } catch (err) {
        return new Response(
          JSON.stringify({ ok: false, error: `Refresh failed: ${String(err)}` }),
          { status: 500, headers: { "Content-Type": "application/json; charset=utf-8" } }
        );
      }
    }

    if (env?.ASSETS) {
      return env.ASSETS.fetch(request);
    }

    return new Response("Not Found", { status: 404 });
  },

  async scheduled(_controller, env) {
    if (!env?.GITHUB_DISPATCH_TOKEN) {
      return;
    }
    await dispatchGithubWorkflow(env, "update_news.yml");
    const istDay = new Intl.DateTimeFormat("en-US", {
      timeZone: "Asia/Kolkata",
      weekday: "short",
    }).format(new Date());
    if (istDay !== "Sat" && istDay !== "Sun") {
      await dispatchGithubWorkflow(env, "update_forecast.yml");
    }
  },
};
