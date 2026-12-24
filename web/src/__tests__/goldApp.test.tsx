import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import {
  applySessionMultiplierToForecast,
  buildDistributionCurve,
  buildSevenDayFanSeries,
  computeTargetOdds,
  formatInr,
  formatIstLiveClock,
  formatIstShortDate,
  getAutomationStatus,
  getNewsFreshnessStatus,
  getNextRateTargetTitle,
  getPricePositionNote,
  getSessionPrecisionBadge,
  getWeekendPulseMessage,
  interpolateCdfProbability,
  isIstWeekend,
  mergeLiveRateIntoForecast,
  reanchorPriceBands,
} from "../lib/goldMath";
import type { GoldNewsPayload, LatestForecast, ScorecardPayload } from "../types/gold";
// @ts-expect-error Worker JS module export tested directly
import workerModule, { calculateRateTable, getIntradayVolMultiplier, parseRssItems, reanchorHorizon1dForLiveRate } from "../../worker/index.js";

const BANNED_JARGON = [
  "gjr-garch",
  "garch",
  "conformal",
  "quantile",
  "winkler",
  "fhs",
  "log-return",
  "std dev",
  "inav",
  "heteroskedasticity",
  "variance",
  "ablation",
  "ewma",
  "kalman",
  "hpd",
  "iqr",
  "har-rv-cj",
  "paxg",
];

function makeLinearCdf(spanHalf = 0.02): number[] {
  return Array.from({ length: 101 }, (_, i) => -spanHalf + (2 * spanHalf * i) / 100);
}

const SAMPLE_RATES = {
  with_gst: {
    "24K": { "10g": 128487, "1g": 12848.7 },
    "22K": { "10g": 117694, "1g": 11769.4 },
    "18K": { "10g": 96365, "1g": 9636.5 },
  },
  without_gst: {
    "24K": { "10g": 124745, "1g": 12474.5 },
    "22K": { "10g": 114266, "1g": 11426.6 },
    "18K": { "10g": 93559, "1g": 9355.9 },
  },
};

const BANDS_1D = {
  safe_low: -0.015,
  likely_low: -0.008,
  median: 0.002,
  likely_high: 0.012,
  safe_high: 0.018,
};

const BANDS_7D = {
  safe_low: -0.048,
  likely_low: -0.028,
  median: 0.006,
  likely_high: 0.036,
  safe_high: 0.054,
};

const SAMPLE_DAILY_PATH_7D = Array.from({ length: 7 }, (_, i) => {
  const day = i + 1;
  const scale = Math.sqrt(day / 7);
  const pct = {
    safe_low: Number((BANDS_7D.safe_low * scale).toFixed(6)),
    likely_low: Number((BANDS_7D.likely_low * scale).toFixed(6)),
    median: Number((BANDS_7D.median * scale).toFixed(6)),
    likely_high: Number((BANDS_7D.likely_high * scale).toFixed(6)),
    safe_high: Number((BANDS_7D.safe_high * scale).toFixed(6)),
  };
  return {
    day,
    date: `2026-12-${15 + i}`,
    bands_pct: pct,
    price_bands: reanchorPriceBands(SAMPLE_RATES, pct),
  };
});

const SAMPLE_LATEST: LatestForecast = {
  schema_version: "1.0",
  generated_at_utc: "2026-12-14T18:08:27+00:00",
  ui_labels: { likely_band: "Likely Range", safe_band: "Safe Outer Range" },
  spot_context: {
    xau_usd: 3661.74,
    xau_source: "gold-api",
    usd_inr: 92.14,
    fx_source: "twelvedata",
    overnight_global_shift_pct: -1.8,
    gst_rate: 0.03,
    ibja_reference_24k_10g: 125780,
    ibja_source: "ibja",
    spot_divergence_warning: null,
  },
  rates: SAMPLE_RATES,
  market_mood: "Calm Market",
  event_alert: null,
  takeaway: "Gold markets look steady right now.",
  horizons: {
    "1d": {
      label: "Tomorrow",
      bands_pct: BANDS_1D,
      cdf_101: makeLinearCdf(0.02),
      price_bands: reanchorPriceBands(SAMPLE_RATES, BANDS_1D),
    },
    "7d": {
      label: "7 Days",
      bands_pct: BANDS_7D,
      cdf_101: makeLinearCdf(0.06),
      price_bands: reanchorPriceBands(SAMPLE_RATES, BANDS_7D),
      daily_path: SAMPLE_DAILY_PATH_7D,
    },
  },
  technicals: {
    summary: {
      overall_signal: "Bullish",
      oscillator_signal: "Bullish",
      moving_average_signal: "Bullish",
      osc_counts: { bullish: 3, neutral: 1, bearish: 0 },
      ma_counts: { bullish: 5, neutral: 0, bearish: 1 },
    },
    pivots_pct_from_spot: {
      s3: -0.025,
      s2: -0.016,
      s1: -0.008,
      pivot: 0.001,
      r1: 0.009,
      r2: 0.017,
      r3: 0.026,
    },
    range_pct_from_spot: {
      high_20d: 0.03,
      low_20d: -0.03,
      high_52w: 0.08,
      low_52w: -0.18,
    },
    oscillators: [
      { name: "RSI (14)", value: "58.4", note: "Positive Momentum", signal: "Bullish" },
      { name: "MACD (12, 26, 9)", value: "+140", note: "Above Signal", signal: "Bullish" },
      { name: "Stochastic (14, 3)", value: "62.1", note: "Mid-Range", signal: "Neutral" },
      { name: "10-Day Momentum", value: "+1.42%", note: "10-session shift", signal: "Bullish" },
    ],
    moving_averages: [
      { period: "20D", sma_pct_from_spot: -0.012, ema_pct_from_spot: -0.009, signal: "Bullish" },
      { period: "50D", sma_pct_from_spot: -0.025, ema_pct_from_spot: -0.018, signal: "Bullish" },
    ],
    macro_pulse: {
      dxy: 104.2,
      real_yield_10y_pct: 1.95,
      vix: 15.8,
      gold_silver_ratio: 88.4,
      nifty_5d_pct: 0.85,
      etf_spread_5d_pct: -0.22,
    },
  },
};

const SAMPLE_NEWS: GoldNewsPayload = {
  schema_version: "1.0",
  generated_at_utc: "2026-12-14T18:23:01+00:00",
  ai_summarized: true,
  surprise_shock_alert: null,
  daily_news_takeaway: "Dollar strength is weighing on gold today.",
  india: [
    {
      headline: "Gold ETF inflows in India surged",
      source: "Kitco",
      url: "https://example.com/in1",
      published_at: "2026-12-14T16:00:00+00:00",
      impact_summary: "Strong domestic ETF buying supports Indian bullion.",
      sentiment_label: "May Push Up",
    },
  ],
  global: [
    {
      headline: "US Dollar rally pressures global gold",
      source: "FXStreet",
      url: "https://example.com/gl1",
      published_at: "2026-12-14T16:30:00+00:00",
      impact_summary: "A stronger dollar pulls international gold lower.",
      sentiment_label: "May Pull Down",
    },
  ],
};

const SAMPLE_SCORECARD: ScorecardPayload = {
  schema_version: "1.0",
  updated_at_utc: "2026-12-14T18:08:27+00:00",
  title: "Accuracy Track Record (Last 30 Days)",
  window_days: 30,
  resolved_days: 2,
  likely_hits: 2,
  safe_hits: 2,
  likely_accuracy_pct: 100,
  safe_accuracy_pct: 100,
  avg_error_inr_10g: 420,
  summary_text: "2 of 2 days landed inside our Likely Range",
  recent_entries: [
    {
      date: "2026-12-13",
      predicted_median_24k_10g: 124500,
      actual_24k_10g: 124850,
      hit_likely: true,
      hit_safe: true,
      error_inr_10g: 350,
    },
    {
      date: "2026-12-14",
      predicted_median_24k_10g: 125000,
      actual_24k_10g: 125490,
      hit_likely: true,
      hit_safe: true,
      error_inr_10g: 490,
    },
  ],
};

describe("India Gold Forecast utilities & worker math", () => {
  it("formats Indian rupee amounts with lakh/crore comma grouping", () => {
    expect(formatInr(128487)).toBe("₹1,28,487");
    expect(formatInr(12848.72, true)).toBe("₹12,848.72");
  });

  it("computes smooth CDF interpolation and target-price odds above & below current rate", () => {
    const cdf = makeLinearCdf(0.02);
    expect(interpolateCdfProbability(cdf, 0)).toBeCloseTo(0.5, 4);

    // Below current rate -> drop probability
    const dropOdds = computeTargetOdds(99_000, 100_000, cdf, "1d");
    expect(dropOdds.direction).toBe("drop");
    expect(dropOdds.probabilityPct).toBe(25);
    expect(dropOdds.strengthLabel).toBe("Possible");
    expect(dropOdds.message).toBe("25% chance it drops to ₹99,000 or lower tomorrow");

    // Above current rate -> rise probability over 7 days
    const riseOdds = computeTargetOdds(101_000, 100_000, cdf, "7d");
    expect(riseOdds.direction).toBe("rise");
    expect(riseOdds.probabilityPct).toBe(25);
    expect(riseOdds.message).toBe("25% chance it rises to ₹1,01,000 or higher within 7 days");
  });

  it("builds 7-day fan cone and distribution curve from real forecast arrays", () => {
    const band1d = SAMPLE_LATEST.horizons["1d"].price_bands.with_gst["24K"]["10g"];
    const band7d = SAMPLE_LATEST.horizons["7d"]!.price_bands.with_gst["24K"]["10g"];
    const fan = buildSevenDayFanSeries(128487, band1d, band7d);

    expect(fan).toHaveLength(8);
    expect(fan[0].likelyLow).toBe(128487);
    expect(fan[1].likelyLow).toBe(band1d.likely_low);
    expect(fan[7].safeHigh).toBe(band7d.safe_high);

    const curve = buildDistributionCurve(128487, SAMPLE_LATEST.horizons["1d"].cdf_101, 20);
    expect(curve).toHaveLength(20);
    expect(Math.max(...curve.map((c) => c.density))).toBeCloseTo(1, 4);

    // Real daily_path overrides fallback interpolation
    const customDay3 = { ...band1d, median: 131234 };
    const fanReal = buildSevenDayFanSeries(128487, band1d, band7d, [
      { day: 3, date: "2026-12-17", band: customDay3 },
    ]);
    expect(fanReal[3].median).toBe(131234);
    expect(fanReal[3].date).toBe("2026-12-17");
  });

  it("computes deterministic purity, unit, and GST ratios in edge worker", () => {
    const table = calculateRateTable(3600, 90);
    const p24Gst = table.with_gst["24K"]["10g"];
    const p24Base = table.without_gst["24K"]["10g"];
    const p22Gst = table.with_gst["22K"]["10g"];
    const p18Gst = table.with_gst["18K"]["10g"];

    expect(p24Gst / p24Base).toBeCloseTo(1.03, 2);
    expect(p22Gst / p24Gst).toBeCloseTo(0.916, 2);
    expect(p18Gst / p24Gst).toBeCloseTo(0.75, 2);
    expect(table.with_gst["24K"]["1g"]).toBeCloseTo(p24Gst / 10, 1);
  });

  it("computes news freshness, automation status, and preserves pipeline timestamp on live merge", () => {
    const now = new Date("2026-12-16T12:00:00Z").getTime();
    expect(getNewsFreshnessStatus("2026-12-16T10:00:00Z", now).label).toBe("Latest");
    expect(getNewsFreshnessStatus("2026-12-15T22:00:00Z", now).label).toBe("Aging");
    expect(getNewsFreshnessStatus("2026-12-14T10:00:00Z", now).label).toBe("Needs Refresh");

    expect(getAutomationStatus(["2026-12-16T08:00:00Z"], now).label).toBe("Automation Active");
    expect(getAutomationStatus(["2026-12-15T20:00:00Z"], now).label).toBe("Automation Delayed");
    expect(getAutomationStatus(["2026-12-14T08:00:00Z"], now).label).toBe("Automation Stalled");

    // IST live clock, short date, and weekend detection
    const satIstMs = new Date("2026-12-19T10:30:00Z").getTime(); // Sat 4:00 PM IST
    const monIstMs = new Date("2026-12-21T05:00:00Z").getTime(); // Mon 10:30 AM IST
    expect(isIstWeekend(satIstMs)).toBe(true);
    expect(isIstWeekend(monIstMs)).toBe(false);
    expect(formatIstLiveClock(satIstMs)).toContain("IST");
    expect(formatIstShortDate("2026-12-21")).toContain("21 Dec");

    const merged = mergeLiveRateIntoForecast(SAMPLE_LATEST, {
      xau_usd: 3700,
      xau_source: "gold-api",
      usd_inr: 92.5,
      fx_source: "twelvedata",
      updated_at_utc: "2026-12-16T12:00:00Z",
      rates: SAMPLE_RATES,
    });
    expect(merged.generated_at_utc).toBe("2026-12-16T12:00:00Z");
    expect(merged.pipeline_generated_at_utc).toBe(SAMPLE_LATEST.generated_at_utc);
    expect(merged.horizons["7d"]?.daily_path).toHaveLength(7);
    expect(
      merged.horizons["7d"]?.daily_path?.[6].price_bands.with_gst["24K"]["10g"].median
    ).toBeCloseTo(
      reanchorPriceBands(SAMPLE_RATES, SAMPLE_DAILY_PATH_7D[6].bands_pct).with_gst["24K"]["10g"].median,
      2
    );
  });

  it("parses gold RSS items cleanly and enforces password on worker trigger endpoint", async () => {
    const sampleXml = `<?xml version="1.0"?><rss><channel>
      <item><title>MCX Gold jumps 1% on weak dollar - www.cnbctv18.com</title><link>https://a/1</link><pubDate>Fri, 18 Dec 2026 08:00:00 GMT</pubDate></item>
      <item><title>Maruti cars price hike - Livemint</title><link>https://a/2</link><pubDate>Fri, 18 Dec 2026 08:00:00 GMT</pubDate></item>
    </channel></rss>`;
    const parsed = parseRssItems(sampleXml, "India Finance", 4);
    expect(parsed).toHaveLength(1);
    expect(parsed[0].source).toBe("CNBC TV18");
    expect(parsed[0].sentiment_label).toBe("May Push Up");

    const badReq = new Request("https://example.com/api/trigger-automation", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password: "wrong-password" }),
    });
    const badResp = await workerModule.fetch(badReq, { ADMIN_REFRESH_PASSWORD: "test-secret-pw" }, {});
    expect(badResp.status).toBe(401);
  });
});

describe("App integration, 7-day charts, simulated odds, theme toggle, and jargon guard", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage?.clear?.();
  });

  function stubFetch(withLive = false) {
    const liveRates = calculateRateTable(3700, 92.5);
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/data/latest.json")) {
          return new Response(JSON.stringify(SAMPLE_LATEST), {
            status: 200,
            headers: { "content-type": "application/json" },
          });
        }
        if (url.includes("/data/news.json")) {
          return new Response(JSON.stringify(SAMPLE_NEWS), {
            status: 200,
            headers: { "content-type": "application/json" },
          });
        }
        if (url.includes("/data/scorecard.json")) {
          return new Response(JSON.stringify(SAMPLE_SCORECARD), {
            status: 200,
            headers: { "content-type": "application/json" },
          });
        }
        if (withLive && url.includes("/api/live-rate")) {
          return new Response(
            JSON.stringify({
              xau_usd: 3700,
              xau_source: "gold-api",
              usd_inr: 92.5,
              fx_source: "frankfurter",
              updated_at_utc: "2026-12-14T18:35:00+00:00",
              rates: liveRates,
            }),
            { status: 200, headers: { "content-type": "application/json" } }
          );
        }
        return new Response("Not Found", { status: 404 });
      })
    );
    return liveRates;
  }

  it("switches purity/GST/news/theme, opens 7-day chart with warning, simulates odds, and contains zero banned jargon", async () => {
    const consoleErrorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    stubFetch(false);

    const { container } = render(<App />);

    const expectedTomorrow24Gst = formatInr(
      SAMPLE_LATEST.horizons["1d"].price_bands.with_gst["24K"]["10g"].median
    );
    await waitFor(() => {
      expect(screen.getByTestId("hero-estimated-price")).toHaveTextContent(expectedTomorrow24Gst);
    });
    expect(screen.getByTestId("today-live-rate")).toHaveTextContent("₹1,28,487");
    expect(screen.getByTestId("hero-accuracy-meter")).toHaveTextContent("100%");

    expect(screen.getAllByText(/Likely/i).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/(Snapshot ·|Markets Closed \(Weekend\))/).length).toBeGreaterThan(0);
    expect(consoleErrorSpy).not.toHaveBeenCalled();

    // Default dark mode -> toggle to light mode -> toggle back to dark mode
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: /Switch to light mode/i }));
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: /Switch to dark mode/i }));
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    // Toggle purity 22K and Base Rate (hero estimated price and today's rate update distinctly)
    fireEvent.click(screen.getByRole("button", { name: "22K" }));
    const expectedTomorrow22Gst = formatInr(
      SAMPLE_LATEST.horizons["1d"].price_bands.with_gst["22K"]["10g"].median
    );
    await waitFor(() => {
      expect(screen.getByTestId("hero-estimated-price")).toHaveTextContent(expectedTomorrow22Gst);
    });
    expect(screen.getByTestId("today-live-rate")).toHaveTextContent("₹1,17,694");

    fireEvent.click(screen.getByRole("button", { name: "Base Rate" }));
    const expectedTomorrow22Base = formatInr(
      SAMPLE_LATEST.horizons["1d"].price_bands.without_gst["22K"]["10g"].median
    );
    await waitFor(() => {
      expect(screen.getByTestId("hero-estimated-price")).toHaveTextContent(expectedTomorrow22Base);
    });
    expect(screen.getByTestId("today-live-rate")).toHaveTextContent("₹1,14,266");

    // Switch to 7 Days view -> verify 7-day estimated price, warning banner, SVG cone, and day-by-day strip appear
    fireEvent.click(screen.getAllByRole("button", { name: "7 Days" })[0]);
    const expected7d22Base = formatInr(
      SAMPLE_LATEST.horizons["7d"]!.price_bands.without_gst["22K"]["10g"].median
    );
    await waitFor(() => {
      expect(screen.getByTestId("hero-estimated-price")).toHaveTextContent(expected7d22Base);
    });
    expect(screen.getByText(/Heads Up: 7-Day Predictions May Be Wrong/i)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /7-day gold price range chart/i })).toBeInTheDocument();
    expect(screen.getByText(/Day-by-Day Expected Price \(Next 7 Days\)/i)).toBeInTheDocument();
    expect(screen.getByText("Day 4")).toBeInTheDocument();

    // Trigger target-odds simulation via +1% chip -> verifies Simulating state then settles
    fireEvent.click(screen.getByRole("button", { name: /\+1%/ }));
    expect(screen.getByText(/Simulating/i)).toBeInTheDocument();
    await waitFor(
      () => {
        expect(screen.queryByText(/Simulating/i)).not.toBeInTheDocument();
      },
      { timeout: 2000 }
    );
    expect(screen.getByText(/chance it rises/i)).toBeInTheDocument();

    // Switch news tab India -> Global
    expect(screen.getByText("Gold ETF inflows in India surged")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "Global" }));
    expect(screen.getByText("US Dollar rally pressures global gold")).toBeInTheDocument();

    // Open Pro Trader view and verify indicator meter + S/R ladder render
    fireEvent.click(screen.getByRole("button", { name: "Pro Trader" }));
    expect(screen.getByLabelText(/Pro Trader Technical/i)).toBeInTheDocument();
    expect(screen.getByText(/What Indicators Say/i)).toBeInTheDocument();
    expect(screen.getByText(/Support & Resistance Levels/i)).toBeInTheDocument();

    // Verify live market gold rate in both USD and INR is rendered visibly (Base Rate is active here)
    expect(screen.getByText(/\$3,661\.74\/oz/)).toBeInTheDocument();
    expect(screen.getByTestId("today-live-rate")).toHaveTextContent(/Today's Live 22K \(10g\):\s*₹1,14,266/);

    // Expand 30-day accuracy chart & automation status panel from footer
    fireEvent.click(screen.getByRole("button", { name: /Automation/i }));
    expect(screen.getByText(/System & Automation Sync Status/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /View Accuracy Chart/i }));
    expect(screen.getByRole("img", { name: /30-day accuracy track record chart/i })).toBeInTheDocument();

    // Strict UI Jargon Guard (checks both Simple & Pro Trader DOM)
    const renderedText = (container.textContent ?? "").toLowerCase();
    for (const term of BANNED_JARGON) {
      expect(renderedText).not.toContain(term);
    }
  }, 15000);

  it("re-anchors tomorrow and 7-day bands and displays Live badge when /api/live-rate returns 200", async () => {
    const liveRates = stubFetch(true);

    render(<App />);
    await waitFor(() => {
      expect(screen.getAllByText(/(Live ·|Markets Closed \(Weekend\))/).length).toBeGreaterThan(0);
    });
    expect(screen.getByTestId("today-live-rate")).toHaveTextContent(
      formatInr(liveRates.with_gst["24K"]["10g"])
    );
    const reanchoredTomorrow = formatInr(
      reanchorPriceBands(liveRates, BANDS_1D).with_gst["24K"]["10g"].median
    );
    await waitFor(() => {
      expect(screen.getByTestId("hero-estimated-price")).toHaveTextContent(reanchoredTomorrow);
    });
  });

  it("auto-fetches /api/live-news when static news > 5h old and supports password-protected manual refresh", async () => {
    const freshEdgeNews: GoldNewsPayload = {
      ...SAMPLE_NEWS,
      generated_at_utc: new Date().toISOString(),
      ai_summarized: false,
      india: [
        {
          headline: "Edge Live Gold Headline",
          source: "CNBC TV18",
          url: "https://example.com/edge1",
          published_at: new Date().toISOString(),
          impact_summary: "Fresh live RSS fallback headline.",
          sentiment_label: "May Push Up",
        },
      ],
    };

    const manualNews: GoldNewsPayload = {
      ...freshEdgeNews,
      india: [
        {
          headline: "Manually Refreshed Gold Story",
          source: "Livemint",
          url: "https://example.com/manual1",
          published_at: new Date().toISOString(),
          impact_summary: "Refreshed manually by admin.",
          sentiment_label: "May Push Up",
        },
      ],
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/data/latest.json")) {
          return new Response(JSON.stringify(SAMPLE_LATEST), { status: 200, headers: { "content-type": "application/json" } });
        }
        if (url.includes("/data/news.json")) {
          return new Response(JSON.stringify(SAMPLE_NEWS), { status: 200, headers: { "content-type": "application/json" } });
        }
        if (url.includes("/data/scorecard.json")) {
          return new Response(JSON.stringify(SAMPLE_SCORECARD), { status: 200, headers: { "content-type": "application/json" } });
        }
        if (url.includes("/api/live-news?trigger=1")) {
          return new Response(JSON.stringify(freshEdgeNews), { status: 200, headers: { "content-type": "application/json" } });
        }
        if (url.includes("/api/trigger-automation")) {
          const parsedBody = JSON.parse(String(init?.body ?? "{}"));
          if (parsedBody.password !== "test-secret-pw") {
            return new Response(JSON.stringify({ ok: false, error: "Incorrect password." }), {
              status: 401,
              headers: { "content-type": "application/json" },
            });
          }
          return new Response(
            JSON.stringify({ ok: true, github_triggered: true, message: "Refreshed now!", news: manualNews }),
            { status: 200, headers: { "content-type": "application/json" } }
          );
        }
        return new Response("Not Found", { status: 404 });
      })
    );

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText("Edge Live Gold Headline")).toBeInTheDocument();
    });

    // Open footer System Status drawer and test wrong password then valid password
    fireEvent.click(screen.getByRole("button", { name: /Automation/i }));
    const pwInput = screen.getByLabelText(/Automation password/i);
    fireEvent.change(pwInput, { target: { value: "bad" } });
    fireEvent.click(screen.getByRole("button", { name: /Trigger Refresh/i }));
    await waitFor(() => {
      expect(screen.getByText("Incorrect password.")).toBeInTheDocument();
    });

    fireEvent.change(pwInput, { target: { value: "test-secret-pw" } });
    fireEvent.click(screen.getByRole("button", { name: /Trigger Refresh/i }));
    await waitFor(() => {
      expect(screen.getByText("Manually Refreshed Gold Story")).toBeInTheDocument();
    });
    expect(screen.getByText("Refreshed now!")).toBeInTheDocument();
  });

  it("scales bands_pct and cdf_101 identically by intraday UTC multiplier and clamps weekends to 1.0", () => {
    const multCurve = Array.from({ length: 24 }, (_, h) => (h === 7 ? 0.45 : 0.8));
    const snapshotWithHourly: LatestForecast = {
      ...SAMPLE_LATEST,
      horizons: {
        ...SAMPLE_LATEST.horizons,
        "1d": {
          ...SAMPLE_LATEST.horizons["1d"],
          remaining_vol_multiplier_by_utc_hour: multCurve,
          weekend_multiplier: 1.0,
        },
      },
    };
    const liveRates = calculateRateTable(3700, 92.5);

    // Weekday 07:00 UTC (12:30 IST) -> exact multiplier 0.45
    const weekdayLive = {
      xau_usd: 3700,
      xau_source: "gold-api",
      usd_inr: 92.5,
      fx_source: "twelvedata",
      updated_at_utc: "2026-12-16T07:00:00Z",
      rates: liveRates,
    };
    const mergedWeekday = mergeLiveRateIntoForecast(snapshotWithHourly, weekdayLive);
    const med = SAMPLE_LATEST.horizons["1d"].bands_pct.median;
    const expectedLikelyLo =
      Math.round((med + (SAMPLE_LATEST.horizons["1d"].bands_pct.likely_low - med) * 0.45) * 1_000_000) /
      1_000_000;
    const cdfMed = SAMPLE_LATEST.horizons["1d"].cdf_101[50];
    const expectedCdf15 =
      Math.round((cdfMed + (SAMPLE_LATEST.horizons["1d"].cdf_101[15] - cdfMed) * 0.45) * 1_000_000) /
      1_000_000;
    expect(mergedWeekday.horizons["1d"].bands_pct.likely_low).toBeCloseTo(expectedLikelyLo, 5);
    expect(mergedWeekday.horizons["1d"].cdf_101[15]).toBeCloseTo(expectedCdf15, 5);

    // Worker helper matches frontend helper identically
    const workerScaled = reanchorHorizon1dForLiveRate(
      snapshotWithHourly.horizons["1d"],
      liveRates,
      new Date("2026-12-16T07:00:00Z")
    );
    expect(workerScaled.bands_pct.likely_low).toBeCloseTo(mergedWeekday.horizons["1d"].bands_pct.likely_low, 5);
    expect(workerScaled.cdf_101[15]).toBeCloseTo(mergedWeekday.horizons["1d"].cdf_101[15], 5);

    // Snapshot-mode session scaling matches live-mode session scaling
    const snapshotScaled = applySessionMultiplierToForecast(
      snapshotWithHourly,
      new Date("2026-12-16T07:00:00Z")
    );
    expect(snapshotScaled.horizons["1d"].bands_pct.likely_low).toBeCloseTo(expectedLikelyLo, 5);
    expect(snapshotScaled.horizons["1d"].cdf_101[15]).toBeCloseTo(expectedCdf15, 5);
    expect(snapshotScaled.horizons["1d"].price_bands.with_gst["24K"]["10g"].likely_low).toBeCloseTo(
      Math.round(SAMPLE_RATES.with_gst["24K"]["10g"] * (1 + expectedLikelyLo) * 100) / 100,
      1
    );

    // Weekend closure: Fri >= 21:00 UTC through Sun < 22:00 UTC forces multiplier = 1.0 in snapshot & live
    expect(getIntradayVolMultiplier(snapshotWithHourly.horizons["1d"], new Date("2026-12-18T21:30:00Z"))).toBe(1.0);
    expect(getIntradayVolMultiplier(snapshotWithHourly.horizons["1d"], new Date("2026-12-19T10:00:00Z"))).toBe(1.0);
    expect(getIntradayVolMultiplier(snapshotWithHourly.horizons["1d"], new Date("2026-12-20T21:00:00Z"))).toBe(1.0);
    expect(getIntradayVolMultiplier(snapshotWithHourly.horizons["1d"], new Date("2026-12-20T22:30:00Z"))).toBe(0.8);
    const snapshotWeekend = applySessionMultiplierToForecast(
      snapshotWithHourly,
      new Date("2026-12-19T10:00:00Z")
    );
    expect(snapshotWeekend.horizons["1d"].bands_pct.likely_low).toBe(
      SAMPLE_LATEST.horizons["1d"].bands_pct.likely_low
    );
  });

  it("applies session multiplier in <App /> snapshot fallback mode when /api/live-rate fails", async () => {
    const nowHour = new Date().getUTCHours();
    const isWk =
      (new Date().getUTCDay() === 5 && nowHour >= 21) ||
      new Date().getUTCDay() === 6 ||
      (new Date().getUTCDay() === 0 && nowHour < 22);
    const activeCurve = Array.from({ length: 24 }, () => 0.5);
    const snapshotAppLatest: LatestForecast = {
      ...SAMPLE_LATEST,
      horizons: {
        ...SAMPLE_LATEST.horizons,
        "1d": {
          ...SAMPLE_LATEST.horizons["1d"],
          remaining_vol_multiplier_by_utc_hour: activeCurve,
          weekend_multiplier: 1.0,
        },
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/data/latest.json")) {
          return new Response(JSON.stringify(snapshotAppLatest), { status: 200, headers: { "content-type": "application/json" } });
        }
        if (url.includes("/data/news.json")) {
          return new Response(JSON.stringify(SAMPLE_NEWS), { status: 200, headers: { "content-type": "application/json" } });
        }
        if (url.includes("/data/scorecard.json")) {
          return new Response(JSON.stringify(SAMPLE_SCORECARD), { status: 200, headers: { "content-type": "application/json" } });
        }
        return new Response("Not Found", { status: 404 });
      })
    );
    render(<App />);
    const expectedMult = isWk ? 1.0 : 0.5;
    const expectedScaledLikelyLo = formatInr(
      SAMPLE_RATES.with_gst["24K"]["10g"] *
        (1 + SAMPLE_LATEST.horizons["1d"].bands_pct.median + (SAMPLE_LATEST.horizons["1d"].bands_pct.likely_low - SAMPLE_LATEST.horizons["1d"].bands_pct.median) * expectedMult)
    );
    await waitFor(() => {
      expect(screen.getByText(expectedScaledLikelyLo)).toBeInTheDocument();
    });
  });

  it("supports 0.22 floor minute-interpolation, fix-boundary skips, and 50% core scaling parity", () => {
    const curve = Array.from({ length: 24 }, (_, h) => {
      if (h === 5) return 0.22;
      if (h === 6) return 0.24;
      if (h === 7) return 0.38;
      if (h === 8) return 0.58;
      if (h === 11) return 0.26;
      if (h === 12) return 0.96;
      return 0.70;
    });
    const base1d = SAMPLE_LATEST.horizons["1d"];
    const withCoreSnapshot: LatestForecast = {
      ...SAMPLE_LATEST,
      horizons: {
        ...SAMPLE_LATEST.horizons,
        "1d": {
          ...base1d,
          bands_pct: {
            ...base1d.bands_pct,
            core_low: -0.004,
            core_high: 0.005,
          },
          remaining_vol_multiplier_by_utc_hour: curve,
          weekend_multiplier: 1.0,
        },
      },
    };
    const h1d = withCoreSnapshot.horizons["1d"];

    // Weekday 05:00 UTC hits 0.22 floor cleanly
    expect(getIntradayVolMultiplier(h1d, new Date("2026-12-16T05:00:00Z"))).toBeCloseTo(0.22, 6);
    // Weekday 07:30 UTC linearly interpolates between hour 7 (0.38) and hour 8 (0.58) -> 0.48
    expect(getIntradayVolMultiplier(h1d, new Date("2026-12-16T07:30:00Z"))).toBeCloseTo(0.48, 6);
    // Fix reset boundary skip at hour 6 (06:20 UTC AM fix) and hour 11 (11:20 UTC PM fix)
    expect(getIntradayVolMultiplier(h1d, new Date("2026-12-16T06:30:00Z"))).toBeCloseTo(0.24, 6);
    expect(getIntradayVolMultiplier(h1d, new Date("2026-12-16T11:30:00Z"))).toBeCloseTo(0.26, 6);
    // Weekend guard forces 1.0
    expect(getIntradayVolMultiplier(h1d, new Date("2026-12-19T07:30:00Z"))).toBe(1.0);

    // 50% core bounds scale identically across live merge, snapshot scaling, and Worker helper
    const liveRates = calculateRateTable(3700, 92.5);
    const ts = "2026-12-16T07:30:00Z";
    const merged = mergeLiveRateIntoForecast(withCoreSnapshot, {
      xau_usd: 3700,
      xau_source: "swissquote",
      usd_inr: 92.5,
      fx_source: "frankfurter",
      updated_at_utc: ts,
      rates: liveRates,
    });
    const workerRes = reanchorHorizon1dForLiveRate(h1d, liveRates, new Date(ts));
    const snapRes = applySessionMultiplierToForecast(withCoreSnapshot, new Date(ts));
    const med = h1d.bands_pct.median;
    const expectedCoreLo = Math.round((med + (-0.004 - med) * 0.48) * 1_000_000) / 1_000_000;
    const expectedCoreHi = Math.round((med + (0.005 - med) * 0.48) * 1_000_000) / 1_000_000;

    expect(merged.horizons["1d"].bands_pct.core_low).toBeCloseTo(expectedCoreLo, 5);
    expect(merged.horizons["1d"].bands_pct.core_high).toBeCloseTo(expectedCoreHi, 5);
    expect(workerRes.bands_pct.core_low).toBeCloseTo(expectedCoreLo, 5);
    expect(snapRes.horizons["1d"].bands_pct.core_high).toBeCloseTo(expectedCoreHi, 5);
    const pb = workerRes.price_bands.with_gst["24K"]["10g"];
    expect(pb.safe_low).toBeLessThanOrEqual(pb.likely_low);
    expect(pb.likely_low).toBeLessThanOrEqual(pb.core_low!);
    expect(pb.core_low!).toBeLessThanOrEqual(pb.median);
    expect(pb.median).toBeLessThanOrEqual(pb.core_high!);
    expect(pb.core_high!).toBeLessThanOrEqual(pb.likely_high);
    expect(pb.likely_high).toBeLessThanOrEqual(pb.safe_high);
  });

  it("renders 3-tier range bar, pure-SVG sparkline, precision pill, and weekend pulse without jargon", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2026-12-20T10:00:00Z")); // Sunday IST & UTC closed
    try {
      const baseBands = SAMPLE_LATEST.horizons["1d"].bands_pct;
      const coreForecast: LatestForecast = {
        ...SAMPLE_LATEST,
        intraday_sparkline: [
          { ts_utc: "2026-12-19T06:00:00+00:00", rate_24k_10g_base: 124100 },
          { ts_utc: "2026-12-19T12:00:00+00:00", rate_24k_10g_base: 124500 },
          { ts_utc: "2026-12-19T18:00:00+00:00", rate_24k_10g_base: 124900 },
          { ts_utc: "2026-12-20T00:00:00+00:00", rate_24k_10g_base: 125200 },
        ],
        horizons: {
          ...SAMPLE_LATEST.horizons,
          "1d": {
            ...SAMPLE_LATEST.horizons["1d"],
            bands_pct: { ...baseBands, core_low: -0.004, core_high: 0.006 },
            price_bands: reanchorPriceBands(SAMPLE_RATES, { ...baseBands, core_low: -0.004, core_high: 0.006 }),
            next_fix_target_by_utc_hour: Array.from({ length: 24 }, (_, h) => (h > 6 && h <= 11 ? "PM_1700_IST" : "AM_1200_IST")),
          },
        },
      };

      const liveRates = calculateRateTable(3700, 92.5);
      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL) => {
          const url = String(input);
          if (url.includes("/data/latest.json")) {
            return new Response(JSON.stringify(coreForecast), { status: 200, headers: { "content-type": "application/json" } });
          }
          if (url.includes("/data/news.json")) {
            return new Response(JSON.stringify(SAMPLE_NEWS), { status: 200, headers: { "content-type": "application/json" } });
          }
          if (url.includes("/data/scorecard.json")) {
            return new Response(JSON.stringify(SAMPLE_SCORECARD), { status: 200, headers: { "content-type": "application/json" } });
          }
          if (url.includes("/api/live-rate")) {
            return new Response(
              JSON.stringify({
                xau_usd: 3700,
                xau_source: "gold-api",
                usd_inr: 92.5,
                fx_source: "frankfurter",
                updated_at_utc: "2026-12-20T10:00:00+00:00",
                weekend_closure: true,
                weekend_pulse: { change_pct_24h: 1.5, status: "surge" },
                rates: liveRates,
              }),
              { status: 200, headers: { "content-type": "application/json" } }
            );
          }
          return new Response("Not Found", { status: 404 });
        })
      );

      const { container, unmount } = render(<App />);
      await waitFor(() => {
        expect(screen.getByTestId("weekend-pulse-banner")).toHaveTextContent(
          "Weekend Global Surge (+1.5%): Monday's opening rate may start higher."
        );
      });
      expect(screen.getByTestId("core-range-bar")).toBeInTheDocument();
      expect(screen.getAllByText(/Most Likely Core/i).length).toBeGreaterThanOrEqual(2);
      expect(screen.getByTestId("price-position-note")).toBeInTheDocument();
      expect(screen.getByTestId("intraday-sparkline-svg")).toBeInTheDocument();
      expect(screen.getByTestId("session-precision-badge")).toHaveTextContent("Weekend · Markets Closed");
      expect(screen.getByTestId("next-rate-horizon")).toBeInTheDocument();

      const domText = (container.textContent ?? "").toLowerCase();
      for (const term of BANNED_JARGON) {
        expect(domText).not.toContain(term);
      }
      unmount();

      // Verify empty/short sparkline hides SVG gracefully & verify helper logic across precision windows
      expect(getWeekendPulseMessage({ change_pct_24h: -1.8, status: "drop" })).toContain("Weekend Global Dip (-1.8%)");
      expect(getWeekendPulseMessage({ change_pct_24h: 0.2, status: "quiet" })).toContain("Weekend Global Pulse: Quiet trading");
      expect(getPricePositionNote(100_000, { safe_low: 97_000, likely_low: 99_000, core_low: 99_600, median: 100_100, core_high: 100_600, likely_high: 101_000, safe_high: 103_000 })).toBe(
        "Current rate sits right in the middle of the expected range."
      );
      expect(getPricePositionNote(99_200, { safe_low: 97_000, likely_low: 99_000, core_low: 99_600, median: 100_100, core_high: 100_600, likely_high: 101_000, safe_high: 103_000 })).toBe(
        "Current rate is near the lower end of today's Likely Range."
      );

      const h1dTest = {
        ...coreForecast.horizons["1d"],
        remaining_vol_multiplier_by_utc_hour: Array.from({ length: 24 }, (_, h) => (h === 3 ? 0.35 : h === 17 ? 0.68 : 0.92)),
      };
      expect(getSessionPrecisionBadge(h1dTest, new Date("2026-12-16T03:00:00Z")).label).toBe("High-Precision Window");
      expect(getSessionPrecisionBadge(h1dTest, new Date("2026-12-16T17:00:00Z")).label).toBe("US Settled · Tighter Range");
      expect(getSessionPrecisionBadge(h1dTest, new Date("2026-12-16T12:00:00Z")).label).toBe("US Session Ahead · Wider Range");
      expect(getNextRateTargetTitle(h1dTest, new Date("2026-12-16T08:00:00Z"))).toBe("Next Rate Target · 5:00 PM IST");
      expect(getNextRateTargetTitle(h1dTest, new Date("2026-12-16T03:00:00Z"))).toBe("Next Rate Target · 12:00 PM IST");

      // Render with <3 sparkline points -> SVG hides cleanly
      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL) => {
          const url = String(input);
          if (url.includes("/data/latest.json")) {
            return new Response(JSON.stringify({ ...coreForecast, intraday_sparkline: [] }), { status: 200, headers: { "content-type": "application/json" } });
          }
          if (url.includes("/data/news.json")) {
            return new Response(JSON.stringify(SAMPLE_NEWS), { status: 200, headers: { "content-type": "application/json" } });
          }
          if (url.includes("/data/scorecard.json")) {
            return new Response(JSON.stringify(SAMPLE_SCORECARD), { status: 200, headers: { "content-type": "application/json" } });
          }
          return new Response("Not Found", { status: 404 });
        })
      );
      render(<App />);
      await waitFor(() => {
        expect(screen.getByTestId("hero-estimated-price")).toBeInTheDocument();
      });
      expect(screen.queryByTestId("intraday-sparkline-svg")).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });
});
