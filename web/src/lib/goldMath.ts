import type {
  DailyHorizonStep,
  ForecastHorizon,
  LatestForecast,
  LiveRateResponse,
  PriceBand,
  PriceBandTable,
  Purity,
  RateTable,
  TaxMode,
  WeekendPulse,
  WeightUnit,
} from "../types/gold";

const inrWholeFormatter = new Intl.NumberFormat("en-IN", {
  maximumFractionDigits: 0,
});

const inrDecimalFormatter = new Intl.NumberFormat("en-IN", {
  minimumFractionDigits: 0,
  maximumFractionDigits: 2,
});

export function formatInr(amount: number, showDecimals = false): string {
  if (!Number.isFinite(amount)) {
    return "₹0";
  }
  const formatted = showDecimals
    ? inrDecimalFormatter.format(amount)
    : inrWholeFormatter.format(Math.round(amount));
  return `₹${formatted}`;
}

export function formatIstTimestamp(isoUtc: string): string {
  const date = new Date(isoUtc);
  if (Number.isNaN(date.getTime())) {
    return "Updated recently";
  }
  return (
    new Intl.DateTimeFormat("en-IN", {
      timeZone: "Asia/Kolkata",
      day: "2-digit",
      month: "short",
      hour: "numeric",
      minute: "2-digit",
      hour12: true,
    }).format(date) + " IST"
  );
}

export function formatIstLiveClock(nowMs = Date.now()): string {
  const date = new Date(nowMs);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  const datePart = new Intl.DateTimeFormat("en-IN", {
    timeZone: "Asia/Kolkata",
    weekday: "short",
    day: "2-digit",
    month: "short",
    year: "numeric",
  }).format(date);
  const timePart = new Intl.DateTimeFormat("en-IN", {
    timeZone: "Asia/Kolkata",
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
    hour12: true,
  }).format(date);
  return `${datePart} · ${timePart} IST`;
}

export function formatIstShortDate(isoOrYmd: string): string {
  const raw = isoOrYmd.trim();
  const date = /^\d{4}-\d{2}-\d{2}$/.test(raw)
    ? new Date(`${raw}T06:00:00Z`)
    : new Date(raw);
  if (Number.isNaN(date.getTime())) {
    return raw;
  }
  return new Intl.DateTimeFormat("en-IN", {
    timeZone: "Asia/Kolkata",
    weekday: "short",
    day: "2-digit",
    month: "short",
  }).format(date);
}

export function isIstWeekend(nowMs = Date.now()): boolean {
  const weekday = new Intl.DateTimeFormat("en-US", {
    timeZone: "Asia/Kolkata",
    weekday: "short",
  }).format(new Date(nowMs));
  return weekday === "Sat" || weekday === "Sun";
}

export function formatRelativeTime(isoUtc: string, nowMs = Date.now()): string {
  const date = new Date(isoUtc);
  if (Number.isNaN(date.getTime())) {
    return "Today";
  }
  const diffMins = Math.max(1, Math.floor((nowMs - date.getTime()) / 60_000));
  if (diffMins < 60) {
    return `${diffMins}m ago`;
  }
  const diffHours = Math.floor(diffMins / 60);
  if (diffHours < 24) {
    return `${diffHours}h ago`;
  }
  const diffDays = Math.floor(diffHours / 24);
  return `${diffDays}d ago`;
}

const PURITIES: Purity[] = ["24K", "22K", "18K"];
const UNITS: WeightUnit[] = ["10g", "1g"];
const TAX_MODES: TaxMode[] = ["with_gst", "without_gst"];

const PURITY_FACTORS: Record<Purity, number> = {
  "24K": 1.0,
  "22K": 0.916,
  "18K": 0.75,
};
const GRAMS_PER_UNIT: Record<WeightUnit, number> = {
  "10g": 10.0,
  "1g": 1.0,
};

export function scaleBase24kRate(
  base24k10g: number,
  purity: Purity,
  unit: WeightUnit,
  taxMode: TaxMode
): number {
  const scaled =
    base24k10g *
    PURITY_FACTORS[purity] *
    (GRAMS_PER_UNIT[unit] / 10.0) *
    (taxMode === "with_gst" ? 1.03 : 1.0);
  return Math.round(scaled * 100) / 100;
}

export function getNextRateTargetTitle(
  horizon1d: LatestForecast["horizons"]["1d"],
  nowDate: Date = new Date()
): string {
  const utcHour = nowDate.getUTCHours();
  const utcMinTotal = utcHour * 60 + nowDate.getUTCMinutes();
  const fallbackFix =
    utcMinTotal > 6 * 60 + 20 && utcMinTotal <= 11 * 60 + 30 ? "PM_1700_IST" : "AM_1200_IST";
  const mapped = horizon1d.next_fix_target_by_utc_hour?.[utcHour];
  const targetFix = mapped === "PM_1700_IST" || mapped === "AM_1200_IST" ? mapped : fallbackFix;

  if (targetFix === "PM_1700_IST") {
    return "Next Rate Target · 5:00 PM IST";
  }
  const istHour = new Date(nowDate.getTime() + 5.5 * 3_600_000).getUTCHours();
  return istHour >= 12 ? "Tomorrow 12:00 PM IST" : "Next Rate Target · 12:00 PM IST";
}

export interface SessionPrecisionBadge {
  label:
    | "Weekend · Markets Closed"
    | "High-Precision Window"
    | "US Settled · Tighter Range"
    | "US Session Ahead · Wider Range";
  tone: "slate" | "emerald" | "sky" | "amber";
  multiplier: number;
  isWeekend: boolean;
}

export function getSessionPrecisionBadge(
  horizon1d: LatestForecast["horizons"]["1d"],
  nowDate: Date = new Date()
): SessionPrecisionBadge {
  const isWeekend = isUtcWeekendMarketClosed(nowDate);
  const multiplier = getIntradayVolMultiplier(horizon1d, nowDate);
  if (isWeekend) {
    return { label: "Weekend · Markets Closed", tone: "slate", multiplier, isWeekend };
  }
  if (multiplier <= 0.45) {
    return { label: "High-Precision Window", tone: "emerald", multiplier, isWeekend };
  }
  if (multiplier <= 0.75) {
    return { label: "US Settled · Tighter Range", tone: "sky", multiplier, isWeekend };
  }
  return { label: "US Session Ahead · Wider Range", tone: "amber", multiplier, isWeekend };
}

export function getPricePositionNote(currentRate: number, band: PriceBand): string {
  if (
    typeof band.core_low === "number" &&
    typeof band.core_high === "number" &&
    currentRate >= band.core_low &&
    currentRate <= band.core_high
  ) {
    return "Current rate sits right in the middle of the expected range.";
  }
  const spanLikely = Math.max(1e-6, band.likely_high - band.likely_low);
  const pos = (currentRate - band.likely_low) / spanLikely;
  if (pos <= 0.3) {
    return "Current rate is near the lower end of today's Likely Range.";
  }
  if (pos >= 0.7) {
    return "Current rate is near the upper end of today's Likely Range.";
  }
  return "Current rate sits right in the middle of the expected range.";
}

export function getWeekendPulseMessage(pulse?: WeekendPulse | null): string | null {
  if (!pulse) {
    return null;
  }
  if (pulse.status === "surge") {
    return `Weekend Global Surge (+${Math.abs(pulse.change_pct_24h).toFixed(1)}%): Monday's opening rate may start higher.`;
  }
  if (pulse.status === "drop") {
    return `Weekend Global Dip (-${Math.abs(pulse.change_pct_24h).toFixed(1)}%): Monday's opening rate may start lower.`;
  }
  return "Weekend Global Pulse: Quiet trading while Indian markets are closed.";
}

export function reanchorPriceBands(rates: RateTable, bandsPct: PriceBand): PriceBandTable {
  const table = {} as PriceBandTable;
  for (const tax of TAX_MODES) {
    table[tax] = {} as Record<Purity, Record<WeightUnit, PriceBand>>;
    for (const purity of PURITIES) {
      table[tax][purity] = {} as Record<WeightUnit, PriceBand>;
      for (const unit of UNITS) {
        const anchor = rates[tax][purity][unit];
        table[tax][purity][unit] = {
          safe_low: Math.round(anchor * (1 + bandsPct.safe_low) * 100) / 100,
          likely_low: Math.round(anchor * (1 + bandsPct.likely_low) * 100) / 100,
          ...(typeof bandsPct.core_low === "number"
            ? { core_low: Math.round(anchor * (1 + bandsPct.core_low) * 100) / 100 }
            : {}),
          median: Math.round(anchor * (1 + bandsPct.median) * 100) / 100,
          ...(typeof bandsPct.core_high === "number"
            ? { core_high: Math.round(anchor * (1 + bandsPct.core_high) * 100) / 100 }
            : {}),
          likely_high: Math.round(anchor * (1 + bandsPct.likely_high) * 100) / 100,
          safe_high: Math.round(anchor * (1 + bandsPct.safe_high) * 100) / 100,
        };
      }
    }
  }
  return table;
}

export function isUtcWeekendMarketClosed(nowDate: Date): boolean {
  const utcDay = nowDate.getUTCDay(); // 0=Sun, 5=Fri, 6=Sat
  const utcHour = nowDate.getUTCHours();
  return (utcDay === 5 && utcHour >= 21) || utcDay === 6 || (utcDay === 0 && utcHour < 22);
}

export function getIntradayVolMultiplier(
  horizon1d: LatestForecast["horizons"]["1d"],
  nowDate: Date = new Date()
): number {
  const mults = horizon1d.remaining_vol_multiplier_by_utc_hour;
  if (!Array.isArray(mults) || mults.length !== 24) {
    return 1.0;
  }
  if (Number.isNaN(nowDate.getTime())) {
    return 1.0;
  }
  if (isUtcWeekendMarketClosed(nowDate)) {
    const wk = horizon1d.weekend_multiplier;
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

export function scaleBandsPctAroundMedian(bandsPct: PriceBand, multiplier: number): PriceBand {
  if (!Number.isFinite(multiplier) || Math.abs(multiplier - 1.0) < 1e-9) {
    return bandsPct;
  }
  const med = bandsPct.median;
  const round6 = (v: number) => Math.round(v * 1_000_000) / 1_000_000;
  return {
    safe_low: round6(med + (bandsPct.safe_low - med) * multiplier),
    likely_low: round6(med + (bandsPct.likely_low - med) * multiplier),
    ...(typeof bandsPct.core_low === "number"
      ? { core_low: round6(med + (bandsPct.core_low - med) * multiplier) }
      : {}),
    median: med,
    ...(typeof bandsPct.core_high === "number"
      ? { core_high: round6(med + (bandsPct.core_high - med) * multiplier) }
      : {}),
    likely_high: round6(med + (bandsPct.likely_high - med) * multiplier),
    safe_high: round6(med + (bandsPct.safe_high - med) * multiplier),
  };
}

export function scaleCdfAroundMedian(cdf101: number[], multiplier: number): number[] {
  if (!Array.isArray(cdf101) || cdf101.length === 0 || !Number.isFinite(multiplier) || Math.abs(multiplier - 1.0) < 1e-9) {
    return cdf101;
  }
  const midIdx = Math.floor((cdf101.length - 1) / 2);
  const med = cdf101[midIdx];
  return cdf101.map((val) => Math.round((med + (val - med) * multiplier) * 1_000_000) / 1_000_000);
}

export function applySessionMultiplierToForecast(
  snapshot: LatestForecast,
  nowDate: Date = new Date()
): LatestForecast {
  const mult = getIntradayVolMultiplier(snapshot.horizons["1d"], nowDate);
  if (Math.abs(mult - 1.0) < 1e-9) {
    return snapshot;
  }
  const scaledBandsPct1d = scaleBandsPctAroundMedian(snapshot.horizons["1d"].bands_pct, mult);
  const scaledCdf1d = scaleCdfAroundMedian(snapshot.horizons["1d"].cdf_101, mult);
  const bands1d = reanchorPriceBands(snapshot.rates, scaledBandsPct1d);

  return {
    ...snapshot,
    horizons: {
      ...snapshot.horizons,
      "1d": {
        ...snapshot.horizons["1d"],
        bands_pct: scaledBandsPct1d,
        cdf_101: scaledCdf1d,
        price_bands: bands1d,
      },
    },
  };
}

export function mergeLiveRateIntoForecast(
  snapshot: LatestForecast,
  live: LiveRateResponse
): LatestForecast {
  const liveDate = new Date(live.updated_at_utc);
  const mult = getIntradayVolMultiplier(snapshot.horizons["1d"], liveDate);
  const scaledBandsPct1d = scaleBandsPctAroundMedian(snapshot.horizons["1d"].bands_pct, mult);
  const scaledCdf1d = scaleCdfAroundMedian(snapshot.horizons["1d"].cdf_101, mult);

  const bands1d = reanchorPriceBands(live.rates, scaledBandsPct1d);
  const horizon7d = snapshot.horizons["7d"];
  const bands7d = horizon7d ? reanchorPriceBands(live.rates, horizon7d.bands_pct) : null;
  const reanchoredDailyPath: DailyHorizonStep[] | undefined = horizon7d?.daily_path?.map(
    (step) => ({
      ...step,
      price_bands: reanchorPriceBands(live.rates, step.bands_pct),
    })
  );

  return {
    ...snapshot,
    generated_at_utc: live.updated_at_utc,
    pipeline_generated_at_utc: snapshot.pipeline_generated_at_utc ?? snapshot.generated_at_utc,
    spot_context: {
      ...snapshot.spot_context,
      xau_usd: live.xau_usd,
      xau_source: live.xau_source,
      usd_inr: live.usd_inr,
      fx_source: live.fx_source,
    },
    weekend_pulse: live.weekend_pulse ?? snapshot.weekend_pulse ?? null,
    rates: live.rates,
    horizons: {
      "1d": {
        ...snapshot.horizons["1d"],
        bands_pct: scaledBandsPct1d,
        cdf_101: scaledCdf1d,
        price_bands: bands1d,
      },
      ...(horizon7d && bands7d
        ? {
            "7d": {
              ...horizon7d,
              price_bands: bands7d,
              ...(reanchoredDailyPath ? { daily_path: reanchoredDailyPath } : {}),
            },
          }
        : {}),
    },
  };
}

/**
 * Smoothly interpolate cumulative probability P(return <= targetReturn)
 * over the 101-point sorted return array (representing 0%..100%).
 */
export function interpolateCdfProbability(cdf101: number[], targetReturn: number): number {
  if (!cdf101 || cdf101.length === 0) {
    return 0.5;
  }
  const n = cdf101.length;
  if (targetReturn <= cdf101[0]) {
    return 0.0;
  }
  if (targetReturn >= cdf101[n - 1]) {
    return 1.0;
  }

  for (let i = 0; i < n - 1; i++) {
    const lo = cdf101[i];
    const hi = cdf101[i + 1];
    if (targetReturn >= lo && targetReturn <= hi) {
      const pLo = i / (n - 1);
      const pHi = (i + 1) / (n - 1);
      if (Math.abs(hi - lo) < 1e-12) {
        return (pLo + pHi) / 2;
      }
      const frac = (targetReturn - lo) / (hi - lo);
      return pLo + frac * (pHi - pLo);
    }
  }
  return 0.5;
}

export interface TargetOddsResult {
  direction: "drop" | "rise";
  probabilityPct: number;
  strengthLabel: "Low chance" | "Possible" | "Likely";
  message: string;
}

export function computeTargetOdds(
  targetPrice: number,
  currentPrice: number,
  cdf101: number[],
  horizon: ForecastHorizon = "1d"
): TargetOddsResult {
  const targetReturn = targetPrice / currentPrice - 1;
  const cdfProb = interpolateCdfProbability(cdf101, targetReturn);
  const isDrop = targetPrice <= currentPrice;
  const rawProb = isDrop ? cdfProb : 1 - cdfProb;
  const probabilityPct = Math.max(1, Math.min(99, Math.round(rawProb * 100)));

  let strengthLabel: "Low chance" | "Possible" | "Likely" = "Low chance";
  if (probabilityPct >= 60) {
    strengthLabel = "Likely";
  } else if (probabilityPct >= 25) {
    strengthLabel = "Possible";
  }

  const formattedTarget = formatInr(targetPrice);
  const horizonPhrase = horizon === "7d" ? "within 7 days" : "tomorrow";
  const message = isDrop
    ? `${probabilityPct}% chance it drops to ${formattedTarget} or lower ${horizonPhrase}`
    : `${probabilityPct}% chance it rises to ${formattedTarget} or higher ${horizonPhrase}`;

  return {
    direction: isDrop ? "drop" : "rise",
    probabilityPct,
    strengthLabel,
    message,
  };
}

export function buildDynamicTakeaway(
  purity: Purity,
  unit: WeightUnit,
  band: PriceBand,
  marketMood: string,
  eventAlert: string | null,
  horizon: ForecastHorizon = "1d"
): string {
  const lo = formatInr(band.likely_low);
  const hi = formatInr(band.likely_high);
  if (horizon === "7d") {
    return `Over the next 7 days, ${purity} gold is estimated between ${lo} and ${hi} per ${unit} — treat multi-day ranges as a rough guide only.`;
  }
  if (eventAlert) {
    return `Major global economic news is scheduled soon, so ${purity} gold may swing between ${lo} and ${hi} per ${unit} tomorrow.`;
  }
  if (marketMood.toLowerCase().includes("swing")) {
    return `Global prices have been choppy recently; ${purity} gold is likely to trade between ${lo} and ${hi} per ${unit} tomorrow.`;
  }
  return `Gold markets look steady right now, with ${purity} rates likely to stay between ${lo} and ${hi} per ${unit} tomorrow.`;
}

export interface FanPoint {
  day: number;
  label: string;
  date?: string;
  safeLow: number;
  likelyLow: number;
  median: number;
  likelyHigh: number;
  safeHigh: number;
}

/**
 * Builds Day 0..Day 7 cone points anchored to currentRate (Day 0),
 * using real daily model trajectory steps when present, or falling back
 * to sqrt(t) scaling between 1d and 7d price bands.
 */
export function buildSevenDayFanSeries(
  currentRate: number,
  band1d: PriceBand,
  band7d: PriceBand,
  dailyPathBands?: Array<{ day: number; date?: string; band: PriceBand }>
): FanPoint[] {
  const points: FanPoint[] = [];
  const sqrt1 = 1;
  const sqrt7 = Math.sqrt(7);
  const stepByDay = new Map((dailyPathBands ?? []).map((s) => [s.day, s]));

  for (let day = 0; day <= 7; day++) {
    if (day === 0) {
      points.push({
        day: 0,
        label: "Now",
        safeLow: currentRate,
        likelyLow: currentRate,
        median: currentRate,
        likelyHigh: currentRate,
        safeHigh: currentRate,
      });
      continue;
    }

    const realStep = stepByDay.get(day);
    if (realStep) {
      points.push({
        day,
        label: `Day ${day}`,
        date: realStep.date,
        safeLow: realStep.band.safe_low,
        likelyLow: realStep.band.likely_low,
        median: realStep.band.median,
        likelyHigh: realStep.band.likely_high,
        safeHigh: realStep.band.safe_high,
      });
      continue;
    }

    if (day === 1) {
      points.push({
        day: 1,
        label: "Day 1",
        safeLow: band1d.safe_low,
        likelyLow: band1d.likely_low,
        median: band1d.median,
        likelyHigh: band1d.likely_high,
        safeHigh: band1d.safe_high,
      });
      continue;
    }
    if (day === 7) {
      points.push({
        day: 7,
        label: "Day 7",
        safeLow: band7d.safe_low,
        likelyLow: band7d.likely_low,
        median: band7d.median,
        likelyHigh: band7d.likely_high,
        safeHigh: band7d.safe_high,
      });
      continue;
    }

    const frac = (Math.sqrt(day) - sqrt1) / (sqrt7 - sqrt1);
    const lerp = (a: number, b: number) => a + (b - a) * frac;
    points.push({
      day,
      label: `Day ${day}`,
      safeLow: lerp(band1d.safe_low, band7d.safe_low),
      likelyLow: lerp(band1d.likely_low, band7d.likely_low),
      median: lerp(band1d.median, band7d.median),
      likelyHigh: lerp(band1d.likely_high, band7d.likely_high),
      safeHigh: lerp(band1d.safe_high, band7d.safe_high),
    });
  }

  return points;
}

export type FreshnessLevel = "fresh" | "aging" | "stale";
export type AutomationLevel = "active" | "delayed" | "stalled";

export interface FreshnessStatus {
  level: FreshnessLevel;
  label: "Latest" | "Aging" | "Needs Refresh";
  ageText: string;
  istText: string;
}

export interface AutomationStatus {
  level: AutomationLevel;
  label: "Automation Active" | "Automation Delayed" | "Automation Stalled";
  ageText: string;
  istText: string;
  latestIso: string;
}

export function getNewsFreshnessStatus(isoUtc: string, nowMs = Date.now()): FreshnessStatus {
  const date = new Date(isoUtc);
  const ts = date.getTime();
  if (Number.isNaN(ts)) {
    return { level: "stale", label: "Needs Refresh", ageText: "Unknown", istText: "Unknown" };
  }
  const ageHours = Math.max(0, (nowMs - ts) / 3_600_000);
  const ageText = formatRelativeTime(isoUtc, nowMs);
  const istText = formatIstTimestamp(isoUtc);

  if (ageHours <= 8) {
    return { level: "fresh", label: "Latest", ageText, istText };
  }
  if (ageHours <= 24) {
    return { level: "aging", label: "Aging", ageText, istText };
  }
  return { level: "stale", label: "Needs Refresh", ageText, istText };
}

export function getAutomationStatus(
  timestamps: Array<string | null | undefined>,
  nowMs = Date.now()
): AutomationStatus {
  let latestTs = -Infinity;
  let latestIso = "";
  for (const iso of timestamps) {
    if (!iso) continue;
    const t = new Date(iso).getTime();
    if (Number.isFinite(t) && t > latestTs) {
      latestTs = t;
      latestIso = iso;
    }
  }

  if (!latestIso || !Number.isFinite(latestTs)) {
    return {
      level: "stalled",
      label: "Automation Stalled",
      ageText: "Unknown",
      istText: "Unknown",
      latestIso: "",
    };
  }

  const ageHours = Math.max(0, (nowMs - latestTs) / 3_600_000);
  const ageText = formatRelativeTime(latestIso, nowMs);
  const istText = formatIstTimestamp(latestIso);

  if (ageHours <= 12) {
    return { level: "active", label: "Automation Active", ageText, istText, latestIso };
  }
  if (ageHours <= 24) {
    return { level: "delayed", label: "Automation Delayed", ageText, istText, latestIso };
  }
  return { level: "stalled", label: "Automation Stalled", ageText, istText, latestIso };
}

export function scaleRelativeLevel(currentRate: number, pctOffset: number): number {
  if (!Number.isFinite(currentRate) || !Number.isFinite(pctOffset)) {
    return currentRate;
  }
  return Math.round(currentRate * (1 + pctOffset) * 100) / 100;
}

export interface DistributionBin {
  price: number;
  ret: number;
  density: number; // normalized 0..1
}

/**
 * Derives a smooth empirical price density curve directly from the 101-point cdf_101 array.
 */
export function buildDistributionCurve(
  currentRate: number,
  cdf101: number[],
  numBins = 28
): DistributionBin[] {
  if (!cdf101 || cdf101.length < 2 || currentRate <= 0) {
    return [];
  }

  const minRet = cdf101[0];
  const maxRet = cdf101[cdf101.length - 1];
  const span = Math.max(1e-6, maxRet - minRet);
  const step = span / (numBins - 1);
  const bandwidth = span * 0.085;

  const bins: DistributionBin[] = [];
  let maxDensity = 0;

  // Evaluate kernel-smoothed derivative of empirical CDF across evenly spaced return bins
  for (let b = 0; b < numBins; b++) {
    const r = minRet + b * step;
    let score = 0;
    for (let i = 0; i < cdf101.length; i++) {
      const z = (r - cdf101[i]) / bandwidth;
      score += Math.exp(-0.5 * z * z);
    }
    if (score > maxDensity) {
      maxDensity = score;
    }
    bins.push({
      ret: r,
      price: currentRate * (1 + r),
      density: score,
    });
  }

  const norm = maxDensity > 0 ? maxDensity : 1;
  return bins.map((bin) => ({
    ...bin,
    density: bin.density / norm,
  }));
}
