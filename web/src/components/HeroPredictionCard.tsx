import { AlertTriangle, CalendarOff, CheckCircle2, ShieldAlert, TrendingDown, TrendingUp } from "lucide-react";
import { useAnimatedNumber } from "../hooks/useAnimatedNumber";
import { buildDynamicTakeaway, formatInr, isIstWeekend } from "../lib/goldMath";
import type {
  ForecastHorizon,
  LatestForecast,
  Purity,
  ScorecardPayload,
  TaxMode,
  WeightUnit,
} from "../types/gold";
import { ForecastCharts } from "./ForecastCharts";

interface HeroPredictionCardProps {
  forecast: LatestForecast;
  scorecard?: ScorecardPayload | null;
  purity: Purity;
  unit: WeightUnit;
  taxMode: TaxMode;
  horizon: ForecastHorizon;
  onHorizonChange: (h: ForecastHorizon) => void;
}

export function HeroPredictionCard({
  forecast,
  scorecard,
  purity,
  unit,
  taxMode,
  horizon,
  onHorizonChange,
}: HeroPredictionCardProps) {
  const currentRate = forecast.rates[taxMode][purity][unit];

  const has7d = Boolean(forecast.horizons["7d"]);
  const activeHorizonKey: ForecastHorizon = horizon === "7d" && has7d ? "7d" : "1d";
  const activeHorizon = forecast.horizons[activeHorizonKey] ?? forecast.horizons["1d"];

  const band1d = forecast.horizons["1d"].price_bands[taxMode][purity][unit];
  const band7d = forecast.horizons["7d"]?.price_bands[taxMode][purity][unit];
  const band = activeHorizon.price_bands[taxMode][purity][unit];

  const estimatedRate = band.median;
  const animatedEstimated = useAnimatedNumber(estimatedRate, 420);
  const deltaInr = estimatedRate - currentRate;
  const deltaPct = currentRate > 0 ? (deltaInr / currentRate) * 100 : 0;
  const deltaPositive = deltaInr >= 0;

  const dailyPath7d = forecast.horizons["7d"]?.daily_path?.map((step) => ({
    day: step.day,
    date: step.date,
    band: step.price_bands[taxMode][purity][unit],
  }));

  const totalSpan = Math.max(1, band.safe_high - band.safe_low);
  const likelyStartPct = Math.max(
    0,
    Math.min(100, ((band.likely_low - band.safe_low) / totalSpan) * 100)
  );
  const likelyWidthPct = Math.max(
    4,
    Math.min(100 - likelyStartPct, ((band.likely_high - band.likely_low) / totalSpan) * 100)
  );
  const nowMarkerPct = Math.max(
    2,
    Math.min(98, ((currentRate - band.safe_low) / totalSpan) * 100)
  );

  const weekendClosed = isIstWeekend();
  const shift = forecast.spot_context.overnight_global_shift_pct;
  const shiftPositive = shift >= 0;
  const highSwings = forecast.market_mood.toLowerCase().includes("swing");
  const takeaway = buildDynamicTakeaway(
    purity,
    unit,
    band,
    forecast.market_mood,
    forecast.event_alert,
    activeHorizonKey
  );

  return (
    <section
      aria-label={
        activeHorizonKey === "7d"
          ? "7-Day Gold Price Outlook"
          : "Tomorrow's Gold Price Forecast"
      }
      className="animate-card-enter relative overflow-hidden rounded-2xl border border-amber-300/70 bg-white p-5 shadow-sm transition-colors duration-300 dark:border-[#E5B84B]/25 dark:bg-gradient-to-b dark:from-[#121822] dark:to-[#0C1017] dark:shadow-2xl dark:shadow-black/40 sm:p-7"
    >
      {/* Subtle bullion top accent hairline */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-amber-400/70 to-transparent dark:via-[#E5B84B]/60"
      />

      {weekendClosed && (
        <div className="mb-4 flex items-start gap-2.5 rounded-xl border border-amber-300/80 bg-amber-50/90 px-3.5 py-2.5 text-xs text-amber-950 dark:border-amber-500/30 dark:bg-amber-500/10 dark:text-amber-200 sm:text-sm">
          <CalendarOff className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
          <div>
            <span className="font-semibold">Gold Markets Closed (Weekend):</span>{" "}
            Global spot &amp; Indian bullion markets are off on Saturday and Sunday and resume Monday. Ranges below point to the next active trading session.
          </div>
        </div>
      )}

      {forecast.event_alert && (
        <div className="mb-4 flex items-center gap-2 rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-2.5 text-sm font-medium text-amber-900 dark:border-amber-500/35 dark:bg-amber-500/10 dark:text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
          <span>{forecast.event_alert}</span>
        </div>
      )}

      {/* Header Row: Live Price + Horizon Switcher */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-widest text-stone-500 dark:text-zinc-400">
            {activeHorizonKey === "7d"
              ? `Estimated ${purity} Price in 7 Days`
              : `Estimated ${purity} Price Tomorrow`}{" "}
            · per {unit} ({taxMode === "with_gst" ? "Incl. 3% GST" : "Base Rate"})
          </p>

          <div className="mt-2 flex flex-wrap items-baseline gap-3">
            <span
              data-testid="hero-estimated-price"
              className="font-mono-num text-4xl font-extrabold tracking-tight text-stone-900 dark:text-white sm:text-5xl"
            >
              {formatInr(animatedEstimated)}
            </span>

            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold ring-1 ${
                deltaPositive
                  ? "bg-emerald-50 text-emerald-700 ring-emerald-200 dark:bg-emerald-500/10 dark:text-emerald-300 dark:ring-emerald-500/25"
                  : "bg-rose-50 text-rose-700 ring-rose-200 dark:bg-rose-500/10 dark:text-rose-300 dark:ring-rose-500/25"
              }`}
            >
              {deltaPositive ? (
                <TrendingUp className="h-3.5 w-3.5" />
              ) : (
                <TrendingDown className="h-3.5 w-3.5" />
              )}
              <span className="tabular-nums">
                {deltaPositive ? "+" : "-"}
                {formatInr(Math.abs(deltaInr))} ({deltaPositive ? "+" : ""}
                {deltaPct.toFixed(2)}%) vs today
              </span>
            </span>

            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold ring-1 ${
                shiftPositive
                  ? "bg-stone-100 text-stone-700 ring-stone-200 dark:bg-white/[0.06] dark:text-zinc-300 dark:ring-white/10"
                  : "bg-stone-100 text-stone-700 ring-stone-200 dark:bg-white/[0.06] dark:text-zinc-300 dark:ring-white/10"
              }`}
            >
              <span className="tabular-nums">
                {shiftPositive ? "+" : ""}
                {shift.toFixed(1)}% global shift
              </span>
            </span>
          </div>

          {forecast.spot_context.ibja_reference_24k_10g !== null && (
            <p className="mt-2 text-xs text-stone-500 dark:text-zinc-400">
              IBJA 24K Benchmark (10g, Base Rate):{" "}
              <span className="font-mono-num font-semibold text-stone-800 dark:text-zinc-200">
                {formatInr(forecast.spot_context.ibja_reference_24k_10g)}
              </span>
            </p>
          )}

          {/* Today's Live Gold Rate in Rupees & Dollars (distinct from Tomorrow/7d Forecast above) */}
          <div className="mt-3 flex flex-wrap items-center gap-2 text-[11px]">
            <span
              data-testid="today-live-rate"
              className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300/80 bg-amber-50/90 px-2.5 py-1 text-amber-950 dark:border-[#E5B84B]/35 dark:bg-[#E5B84B]/12 dark:text-[#F5D076]"
            >
              <span className="font-medium">
                Today&apos;s Live {purity} ({unit}):
              </span>
              <strong className="font-mono-num font-bold">
                {formatInr(currentRate)}
              </strong>
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-stone-200/90 bg-stone-100/75 px-2.5 py-1 text-stone-600 dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-300">
              <span className="text-stone-500 dark:text-zinc-400">Global Spot:</span>
              <strong className="font-mono-num font-semibold text-stone-900 dark:text-white">
                ${forecast.spot_context.xau_usd.toLocaleString("en-US", {
                  minimumFractionDigits: 2,
                  maximumFractionDigits: 2,
                })}
                /oz
              </strong>
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-stone-200/90 bg-stone-100/75 px-2.5 py-1 text-stone-600 dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-300">
              <span className="text-stone-500 dark:text-zinc-400">USD/INR:</span>
              <strong className="font-mono-num font-semibold text-stone-900 dark:text-white">
                ₹{forecast.spot_context.usd_inr.toFixed(2)}
              </strong>
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Tomorrow vs 7 Days Horizon Toggle */}
          {has7d && (
            <div
              role="group"
              aria-label="Forecast horizon"
              className="inline-flex rounded-lg border border-stone-200 bg-stone-100 p-0.5 dark:border-white/10 dark:bg-white/[0.04]"
            >
              <button
                type="button"
                onClick={() => onHorizonChange("1d")}
                aria-pressed={activeHorizonKey === "1d"}
                className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-all duration-200 ${
                  activeHorizonKey === "1d"
                    ? "bg-white text-stone-900 shadow-xs dark:bg-[#E5B84B] dark:text-stone-950"
                    : "text-stone-600 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-100"
                }`}
              >
                Tomorrow
              </button>
              <button
                type="button"
                onClick={() => onHorizonChange("7d")}
                aria-pressed={activeHorizonKey === "7d"}
                className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-all duration-200 ${
                  activeHorizonKey === "7d"
                    ? "bg-white text-stone-900 shadow-xs dark:bg-amber-500/20 dark:text-[#F5D076] dark:ring-1 dark:ring-[#E5B84B]/40"
                    : "text-stone-600 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-100"
                }`}
              >
                7 Days
              </button>
            </div>
          )}

          <span
            className={`inline-flex items-center rounded-full px-3 py-1.5 text-xs font-semibold ring-1 ${
              highSwings
                ? "bg-amber-100 text-amber-900 ring-amber-300 dark:bg-amber-500/15 dark:text-amber-300 dark:ring-amber-500/30"
                : "bg-emerald-50 text-emerald-800 ring-emerald-200 dark:bg-emerald-500/10 dark:text-emerald-300 dark:ring-emerald-500/25"
            }`}
          >
            Market Mood: {forecast.market_mood}
          </span>
        </div>
      </div>

      {/* Big Prominent 7-Day Caution Banner */}
      {activeHorizonKey === "7d" && (
        <div
          role="alert"
          className="mt-5 flex items-start gap-3 rounded-xl border-2 border-rose-400/70 bg-rose-50 px-4 py-3 text-rose-950 dark:border-rose-500/45 dark:bg-rose-500/10 dark:text-rose-100"
        >
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-rose-600 dark:text-rose-400" />
          <div className="text-xs leading-relaxed sm:text-sm">
            <p className="font-bold uppercase tracking-wide text-rose-800 dark:text-rose-300">
              Heads Up: 7-Day Predictions May Be Wrong
            </p>
            <p className="mt-0.5 text-rose-900/90 dark:text-rose-200/85">
              A full week leaves plenty of room for surprise global news, sudden US dollar moves,
              or policy changes. Use this wider 7-day range as a rough guide only — tomorrow&apos;s
              range is far more reliable.
            </p>
          </div>
        </div>
      )}

      {/* Expected Price Range Bar */}
      <div className="mt-6 rounded-xl border border-stone-200/80 bg-stone-50/90 p-4 dark:border-white/[0.08] dark:bg-[#0B1017] sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-bold text-stone-800 dark:text-zinc-100">
            {activeHorizonKey === "7d"
              ? "Next 7 Days Expected Price Range"
              : "Tomorrow's Expected Price Range"}
          </h2>
          <div className="flex items-center gap-4 text-xs text-stone-600 dark:text-zinc-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-4 rounded-sm bg-amber-400 dark:bg-[#E5B84B]" />
              <span>Likely Range</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-4 rounded-sm bg-amber-100 ring-1 ring-amber-200 dark:bg-white/[0.08] dark:ring-white/15" />
              <span>Safe Outer Range</span>
            </span>
          </div>
        </div>

        {/* Visual nested horizontal gauge */}
        <div className="relative pt-7 pb-2">
          <div
            className="absolute top-0 -translate-x-1/2 text-center transition-all duration-500 ease-out"
            style={{ left: `${nowMarkerPct}%` }}
          >
            <span className="inline-block rounded-md bg-stone-900 px-2 py-0.5 font-mono-num text-[10px] font-bold text-white shadow-xs dark:bg-zinc-100 dark:text-stone-950">
              Now
            </span>
          </div>

          <div className="relative h-6 w-full overflow-hidden rounded-full bg-amber-100/90 ring-1 ring-amber-200 dark:bg-white/[0.06] dark:ring-white/10">
            <div
              className="absolute top-0 h-full rounded-full bg-gradient-to-r from-amber-400 via-amber-400 to-amber-500 shadow-inner transition-all duration-500 ease-out dark:from-[#C9942A] dark:via-[#E5B84B] dark:to-[#F3CB6B]"
              style={{
                left: `${likelyStartPct}%`,
                width: `${likelyWidthPct}%`,
              }}
            />
            <div
              className="absolute top-0 h-full w-0.5 bg-stone-900 transition-all duration-500 ease-out dark:bg-white"
              style={{ left: `${nowMarkerPct}%` }}
            />
          </div>
        </div>

        {/* Boundary Rupee Labels */}
        <div className="mt-3 grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-4 sm:gap-3">
          <div className="rounded-lg border border-stone-200/80 bg-white px-3 py-2.5 dark:border-white/[0.07] dark:bg-white/[0.03]">
            <p className="text-[11px] font-medium text-stone-500 dark:text-zinc-400">
              Safe Outer Low
            </p>
            <p className="mt-0.5 font-mono-num font-bold text-stone-800 dark:text-zinc-200">
              {formatInr(band.safe_low)}
            </p>
          </div>
          <div className="rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-2.5 dark:border-[#E5B84B]/30 dark:bg-[#E5B84B]/10">
            <p className="text-[11px] font-medium text-amber-800 dark:text-[#F5D076]">
              Likely Low
            </p>
            <p className="mt-0.5 font-mono-num font-bold text-stone-900 dark:text-white">
              {formatInr(band.likely_low)}
            </p>
          </div>
          <div className="rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-2.5 dark:border-[#E5B84B]/30 dark:bg-[#E5B84B]/10">
            <p className="text-[11px] font-medium text-amber-800 dark:text-[#F5D076]">
              Likely High
            </p>
            <p className="mt-0.5 font-mono-num font-bold text-stone-900 dark:text-white">
              {formatInr(band.likely_high)}
            </p>
          </div>
          <div className="rounded-lg border border-stone-200/80 bg-white px-3 py-2.5 dark:border-white/[0.07] dark:bg-white/[0.03]">
            <p className="text-[11px] font-medium text-stone-500 dark:text-zinc-400">
              Safe Outer High
            </p>
            <p className="mt-0.5 font-mono-num font-bold text-stone-800 dark:text-zinc-200">
              {formatInr(band.safe_high)}
            </p>
          </div>
        </div>

        {/* Real-data SVG charts: 7-day cone + distribution cluster curve */}
        <ForecastCharts
          horizon={activeHorizonKey}
          currentRate={currentRate}
          band1d={band1d}
          band7d={band7d}
          cdf101={activeHorizon.cdf_101}
          dailyPath7d={dailyPath7d}
        />

        {/* Visible Model Accuracy Meter (Above/Near the Fold) */}
        {scorecard && scorecard.resolved_days > 0 && (
          <div
            data-testid="hero-accuracy-meter"
            className="mt-4 rounded-xl border border-stone-200/80 bg-white/80 p-3.5 dark:border-white/[0.08] dark:bg-white/[0.03] sm:px-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
                <span className="text-xs font-bold uppercase tracking-wider text-stone-800 dark:text-zinc-100">
                  Prediction Accuracy Meter
                </span>
                <span className="rounded-full bg-stone-100 px-2 py-0.5 text-[10px] font-medium text-stone-600 dark:bg-white/[0.06] dark:text-zinc-400">
                  Last {scorecard.resolved_days}{" "}
                  {scorecard.resolved_days === 1 ? "day" : "days"}
                </span>
              </div>
              {scorecard.avg_error_inr_10g !== null && (
                <span className="font-mono-num text-[11px] font-semibold text-stone-600 dark:text-zinc-300">
                  Avg daily miss: ±{formatInr(scorecard.avg_error_inr_10g)}/10g
                </span>
              )}
            </div>

            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
              {/* Safe Range Accuracy Meter */}
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium text-stone-600 dark:text-zinc-300">
                    Safe Outer Range Accuracy
                  </span>
                  <span className="font-mono-num font-bold text-emerald-700 dark:text-emerald-400">
                    {scorecard.safe_accuracy_pct !== null
                      ? `${scorecard.safe_accuracy_pct.toFixed(0)}%`
                      : "—"}{" "}
                    <span className="font-normal text-stone-400 dark:text-zinc-500">
                      ({scorecard.safe_hits}/{scorecard.resolved_days})
                    </span>
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-stone-200 dark:bg-white/[0.08]">
                  <div
                    className="h-full rounded-full bg-emerald-500 transition-all duration-700 ease-out dark:bg-emerald-400"
                    style={{
                      width: `${Math.max(4, Math.min(100, scorecard.safe_accuracy_pct ?? 0))}%`,
                    }}
                  />
                </div>
              </div>

              {/* Likely Range Accuracy Meter */}
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium text-stone-600 dark:text-zinc-300">
                    Likely Range Accuracy
                  </span>
                  <span className="font-mono-num font-bold text-amber-700 dark:text-[#F5D076]">
                    {scorecard.likely_accuracy_pct !== null
                      ? `${scorecard.likely_accuracy_pct.toFixed(0)}%`
                      : "—"}{" "}
                    <span className="font-normal text-stone-400 dark:text-zinc-500">
                      ({scorecard.likely_hits}/{scorecard.resolved_days})
                    </span>
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-stone-200 dark:bg-white/[0.08]">
                  <div
                    className="h-full rounded-full bg-amber-500 transition-all duration-700 ease-out dark:bg-[#E5B84B]"
                    style={{
                      width: `${Math.max(4, Math.min(100, scorecard.likely_accuracy_pct ?? 0))}%`,
                    }}
                  />
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      <p className="mt-4 text-sm leading-relaxed text-stone-700 dark:text-zinc-300">
        {takeaway}
      </p>
    </section>
  );
}
