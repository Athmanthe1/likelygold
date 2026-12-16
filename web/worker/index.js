/**
 * Lightweight Cloudflare Worker edge endpoint (<10ms CPU).
 * Serves cached live Indian gold parity rates at GET /api/live-rate.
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

async function fetchSpotGold(env) {
  try {
    const data = await fetchJsonWithTimeout("https://api.gold-api.com/price/XAU");
    const price = Number(data?.price);
    if (Number.isFinite(price) && price > 0) {
      return { price, source: "gold-api" };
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

async function fetchUsdInr(env) {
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

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);

    if (url.pathname === "/api/live-rate" && request.method === "GET") {
      const cache = typeof caches !== "undefined" ? caches.default : null;
      const cacheKey = new Request("https://edge-cache.internal/api/live-rate", { method: "GET" });

      if (cache) {
        const cached = await cache.match(cacheKey);
        if (cached) {
          return cached;
        }
      }

      try {
        const [spot, fx] = await Promise.all([fetchSpotGold(env), fetchUsdInr(env)]);
        const payload = {
          xau_usd: round2(spot.price),
          xau_source: spot.source,
          usd_inr: Math.round(fx.rate * 10000) / 10000,
          fx_source: fx.source,
          updated_at_utc: new Date().toISOString(),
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
          {
            status: 503,
            headers: { "Content-Type": "application/json; charset=utf-8" },
          }
        );
      }
    }

    if (env?.ASSETS) {
      return env.ASSETS.fetch(request);
    }

    return new Response("Not Found", { status: 404 });
  },

  async scheduled(_controller, env) {
    const token = env?.GITHUB_DISPATCH_TOKEN;
    if (!token) {
      return;
    }
    const repo = env?.GITHUB_REPO || "Athmanthe1/likelygold";
    const resp = await fetch(
      `https://api.github.com/repos/${repo}/actions/workflows/update_forecast.yml/dispatches`,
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
      throw new Error(`GitHub dispatch failed: HTTP ${resp.status}`);
    }
  },
};
