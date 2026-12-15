import { Activity, ArrowDownRight, ArrowUpRight, Gauge, Globe2, Layers } from "lucide-react";
import { formatInr, scaleRelativeLevel } from "../lib/goldMath";
import type {
  LatestForecast,
  Purity,
  ScorecardPayload,
  SignalDirection,
  TaxMode,
  WeightUnit,
} from "../types/gold";

interface ProTraderPanelProps {
  forecast: LatestForecast;
  scorecard: ScorecardPayload | null;
  purity: Purity;
  unit: WeightUnit;
  taxMode: TaxMode;
}

function signalBadgeClass(sig: string): string {
  const lower = sig.toLowerCase();
  if (lower.includes("bullish")) {
    return "bg-emerald-50 text-emerald-700 ring-emerald-200 dark:bg-emerald-500/10 dark:text-emerald-300 dark:ring-emerald-500/30";
  }
  if (lower.includes("bearish")) {
    return "bg-rose-50 text-rose-700 ring-rose-200 dark:bg-rose-500/10 dark:text-rose-300 dark:ring-rose-500/30";
  }
  return "bg-stone-100 text-stone-700 ring-stone-200 dark:bg-white/[0.06] dark:text-zinc-300 dark:ring-white/10";
}

function SignalDot({ signal }: { signal: SignalDirection }) {
  const cls =
    signal === "Bullish"
      ? "bg-emerald-500 dark:bg-emerald-400"
      : signal === "Bearish"
        ? "bg-rose-500 dark:bg-rose-400"
        : "bg-stone-400 dark:bg-zinc-500";
  return <span className={`inline-block h-2 w-2 rounded-full ${cls}`} />;
}

export function ProTraderPanel({
  forecast,
  scorecard,
  purity,
  unit,
  taxMode,
}: ProTraderPanelProps) {
  const tech = forecast.technicals;
  if (!tech) {
    return (
      <section
        aria-label="Pro Trader Technical View"
        className="animate-card-enter rounded-2xl border border-stone-200 bg-white p-5 text-xs text-stone-600 shadow-sm dark:border-white/[0.08] dark:bg-[#0E131B] dark:text-zinc-400"
      >
        Pro Trader technical indicators will appear after the next forecast data sync.
      </section>
    );
  }

  const currentRate = forecast.rates[taxMode][purity][unit];
  const bands1d = forecast.horizons["1d"].bands_pct;
  const bands7d = forecast.horizons["7d"]?.bands_pct;

  const totalVotes =
    tech.summary.osc_counts.bullish +
    tech.summary.osc_counts.neutral +
    tech.summary.osc_counts.bearish +
    tech.summary.ma_counts.bullish +
    tech.summary.ma_counts.neutral +
    tech.summary.ma_counts.bearish;
  const totalBullish = tech.summary.osc_counts.bullish + tech.summary.ma_counts.bullish;
  const totalBearish = tech.summary.osc_counts.bearish + tech.summary.ma_counts.bearish;
  const gaugePct =
    totalVotes > 0
      ? Math.max(6, Math.min(94, 50 + ((totalBullish - totalBearish) / totalVotes) * 44))
      : 50;

  const pivotLadder = [
    { key: "R3", label: "Resistance 3", pct: tech.pivots_pct_from_spot.r3, tone: "res" },
    { key: "R2", label: "Resistance 2", pct: tech.pivots_pct_from_spot.r2, tone: "res" },
    { key: "R1", label: "Resistance 1", pct: tech.pivots_pct_from_spot.r1, tone: "res" },
    { key: "PP", label: "Pivot Point", pct: tech.pivots_pct_from_spot.pivot, tone: "piv" },
    { key: "S1", label: "Support 1", pct: tech.pivots_pct_from_spot.s1, tone: "sup" },
    { key: "S2", label: "Support 2", pct: tech.pivots_pct_from_spot.s2, tone: "sup" },
    { key: "S3", label: "Support 3", pct: tech.pivots_pct_from_spot.s3, tone: "sup" },
  ] as const;

  const s3Val = scaleRelativeLevel(currentRate, tech.pivots_pct_from_spot.s3);
  const r3Val = scaleRelativeLevel(currentRate, tech.pivots_pct_from_spot.r3);
  const ladderSpan = Math.max(1, r3Val - s3Val);
  const spotLadderPct = Math.max(2, Math.min(98, ((currentRate - s3Val) / ladderSpan) * 100));

  return (
    <section
      aria-label="Pro Trader Technical Dashboard"
      className="animate-card-enter space-y-5 rounded-2xl border border-amber-300/60 bg-white p-5 shadow-sm transition-colors duration-300 dark:border-[#E5B84B]/25 dark:bg-[#0D121A] sm:p-6"
    >
      {/* Header + Disclaimer */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-stone-200/80 pb-4 dark:border-white/[0.08]">
        <div className="flex items-center gap-2.5">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-amber-100 text-amber-800 dark:bg-[#E5B84B]/15 dark:text-[#F5D076]">
            <Gauge className="h-4 w-4" />
          </span>
          <div>
            <h2 className="text-base font-bold text-stone-900 dark:text-zinc-100">
              Pro Trader Technical Desk · {purity} ({unit})
            </h2>
            <p className="text-[11px] text-stone-500 dark:text-zinc-400">
              What indicators &amp; support/resistance levels say — technical trend read, not financial advice
            </p>
          </div>
        </div>

        <span
          className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-bold ring-1 ${signalBadgeClass(
            tech.summary.overall_signal
          )}`}
        >
          {tech.summary.overall_signal}
        </span>
      </div>

      {/* 1. Indicator Meter ("What Indicators Say") */}
      <div className="rounded-xl border border-stone-200/80 bg-stone-50/90 p-4 dark:border-white/[0.07] dark:bg-[#090D13]">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-bold uppercase tracking-wider text-stone-700 dark:text-zinc-200">
            What Indicators Say
          </span>
          <div className="flex flex-wrap items-center gap-3 text-[11px] text-stone-600 dark:text-zinc-400">
            <span>
              Moving Averages:{" "}
              <strong className="text-emerald-700 dark:text-emerald-300">
                {tech.summary.ma_counts.bullish} Bullish
              </strong>{" "}
              ·{" "}
              <strong className="text-rose-700 dark:text-rose-300">
                {tech.summary.ma_counts.bearish} Bearish
              </strong>
            </span>
            <span className="hidden text-stone-300 dark:text-zinc-700 sm:inline">|</span>
            <span>
              Oscillators:{" "}
              <strong className="text-emerald-700 dark:text-emerald-300">
                {tech.summary.osc_counts.bullish} Bullish
              </strong>{" "}
              · <strong>{tech.summary.osc_counts.neutral} Neutral</strong> ·{" "}
              <strong className="text-rose-700 dark:text-rose-300">
                {tech.summary.osc_counts.bearish} Bearish
              </strong>
            </span>
          </div>
        </div>

        {/* Spectrum Gauge */}
        <div className="mt-3">
          <div className="relative h-3 w-full overflow-hidden rounded-full bg-gradient-to-r from-rose-500/80 via-stone-300 to-emerald-500/80 dark:from-rose-500/60 dark:via-zinc-700 dark:to-emerald-500/60">
            <div
              className="absolute top-0 h-full w-1.5 -translate-x-1/2 rounded-full bg-stone-950 ring-2 ring-white transition-all duration-500 dark:bg-white dark:ring-[#090D13]"
              style={{ left: `${gaugePct}%` }}
            />
          </div>
          <div className="mt-1.5 flex justify-between text-[10px] font-semibold uppercase tracking-wide text-stone-400 dark:text-zinc-500">
            <span>Strong Bearish</span>
            <span>Neutral</span>
            <span>Strong Bullish</span>
          </div>
        </div>
      </div>

      {/* 2. Two-Column Grid: Oscillators + Moving Averages */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Oscillators */}
        <div className="rounded-xl border border-stone-200/80 bg-stone-50/70 p-4 dark:border-white/[0.07] dark:bg-[#090D13]">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-stone-700 dark:text-zinc-200">
              <Activity className="h-3.5 w-3.5 text-amber-600 dark:text-[#E5B84B]" />
              Oscillators
            </h3>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ${signalBadgeClass(
                tech.summary.oscillator_signal
              )}`}
            >
              {tech.summary.oscillator_signal}
            </span>
          </div>

          <div className="divide-y divide-stone-200/70 dark:divide-white/[0.06]">
            {tech.oscillators.map((osc) => (
              <div key={osc.name} className="flex items-center justify-between gap-2 py-2.5 first:pt-0 last:pb-0">
                <div>
                  <p className="text-xs font-semibold text-stone-800 dark:text-zinc-200">
                    {osc.name}
                  </p>
                  <p className="text-[11px] text-stone-500 dark:text-zinc-500">{osc.note}</p>
                </div>
                <div className="flex items-center gap-2.5">
                  <span className="font-mono-num text-xs font-bold text-stone-900 dark:text-white">
                    {osc.value}
                  </span>
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ${signalBadgeClass(
                      osc.signal
                    )}`}
                  >
                    <SignalDot signal={osc.signal} />
                    {osc.signal}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Moving Averages Ladder */}
        <div className="rounded-xl border border-stone-200/80 bg-stone-50/70 p-4 dark:border-white/[0.07] dark:bg-[#090D13]">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-stone-700 dark:text-zinc-200">
              <Layers className="h-3.5 w-3.5 text-amber-600 dark:text-[#E5B84B]" />
              Moving Averages (SMA / EMA)
            </h3>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ${signalBadgeClass(
                tech.summary.moving_average_signal
              )}`}
            >
              {tech.summary.moving_average_signal}
            </span>
          </div>

          <div className="divide-y divide-stone-200/70 dark:divide-white/[0.06]">
            {tech.moving_averages.map((ma) => {
              const smaPrice = scaleRelativeLevel(currentRate, ma.sma_pct_from_spot);
              const emaPrice = scaleRelativeLevel(currentRate, ma.ema_pct_from_spot);
              return (
                <div key={ma.period} className="flex items-center justify-between gap-2 py-2 first:pt-0 last:pb-0 text-xs">
                  <span className="font-mono-num font-bold text-stone-700 dark:text-zinc-300">
                    {ma.period}
                  </span>
                  <div className="flex items-center gap-3 font-mono-num text-[11px] text-stone-600 dark:text-zinc-400">
                    <span>
                      SMA{" "}
                      <strong className="text-stone-900 dark:text-zinc-100">
                        {formatInr(smaPrice)}
                      </strong>
                    </span>
                    <span className="hidden sm:inline">
                      EMA{" "}
                      <strong className="text-stone-900 dark:text-zinc-100">
                        {formatInr(emaPrice)}
                      </strong>
                    </span>
                  </div>
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ${signalBadgeClass(
                      ma.signal
                    )}`}
                  >
                    {ma.signal === "Bullish" ? (
                      <ArrowUpRight className="h-3 w-3" />
                    ) : ma.signal === "Bearish" ? (
                      <ArrowDownRight className="h-3 w-3" />
                    ) : null}
                    {ma.signal}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* 3. Support & Resistance Price Ladder */}
      <div className="rounded-xl border border-stone-200/80 bg-stone-50/70 p-4 dark:border-white/[0.07] dark:bg-[#090D13]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-stone-700 dark:text-zinc-200">
              Support &amp; Resistance Levels (Classic Pivots)
            </h3>
            <p className="text-[11px] text-stone-500 dark:text-zinc-400">
              20D Range:{" "}
              <span className="font-mono-num font-semibold text-stone-700 dark:text-zinc-300">
                {formatInr(scaleRelativeLevel(currentRate, tech.range_pct_from_spot.low_20d))} –{" "}
                {formatInr(scaleRelativeLevel(currentRate, tech.range_pct_from_spot.high_20d))}
              </span>{" "}
              · 52W Range:{" "}
              <span className="font-mono-num font-semibold text-stone-700 dark:text-zinc-300">
                {formatInr(scaleRelativeLevel(currentRate, tech.range_pct_from_spot.low_52w))} –{" "}
                {formatInr(scaleRelativeLevel(currentRate, tech.range_pct_from_spot.high_52w))}
              </span>
            </p>
          </div>
          <span className="font-mono-num rounded-md bg-stone-900 px-2 py-1 text-[11px] font-bold text-white dark:bg-[#E5B84B] dark:text-stone-950">
            Spot: {formatInr(currentRate)}
          </span>
        </div>

        {/* Visual S3..R3 bar with live spot pin */}
        <div className="relative mt-4 mb-3 h-3 w-full rounded-full bg-gradient-to-r from-emerald-500/35 via-amber-400/35 to-rose-500/35 ring-1 ring-stone-200 dark:ring-white/10">
          <div
            className="absolute top-0 h-full w-1.5 -translate-x-1/2 rounded-full bg-stone-900 ring-2 ring-white transition-all duration-500 dark:bg-white dark:ring-[#090D13]"
            style={{ left: `${spotLadderPct}%` }}
            title={`Current rate: ${formatInr(currentRate)}`}
          />
        </div>

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
          {pivotLadder.map((lvl) => {
            const price = scaleRelativeLevel(currentRate, lvl.pct);
            const boxClass =
              lvl.tone === "res"
                ? "border-rose-200/80 bg-rose-50/50 dark:border-rose-500/20 dark:bg-rose-500/[0.06]"
                : lvl.tone === "sup"
                  ? "border-emerald-200/80 bg-emerald-50/50 dark:border-emerald-500/20 dark:bg-emerald-500/[0.06]"
                  : "border-amber-300/80 bg-amber-50/70 dark:border-[#E5B84B]/35 dark:bg-[#E5B84B]/10";
            return (
              <div key={lvl.key} className={`rounded-lg border px-2.5 py-2 ${boxClass}`}>
                <div className="flex items-center justify-between text-[10px] font-bold">
                  <span className="text-stone-700 dark:text-zinc-200">{lvl.key}</span>
                  <span className="font-mono-num text-stone-500 dark:text-zinc-400">
                    {lvl.pct >= 0 ? "+" : ""}
                    {(lvl.pct * 100).toFixed(2)}%
                  </span>
                </div>
                <p className="mt-0.5 font-mono-num text-xs font-bold text-stone-900 dark:text-white">
                  {formatInr(price)}
                </p>
              </div>
            );
          })}
        </div>
      </div>

      {/* 4. Macro Pulse & Forecast Diagnostics */}
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-xl border border-stone-200/80 bg-stone-50/70 px-3 py-2.5 dark:border-white/[0.07] dark:bg-[#090D13]">
          <p className="inline-flex items-center gap-1 text-[10px] font-semibold uppercase text-stone-500 dark:text-zinc-400">
            <Globe2 className="h-3 w-3" /> US Dollar (DXY)
          </p>
          <p className="mt-1 font-mono-num text-sm font-bold text-stone-900 dark:text-white">
            {tech.macro_pulse.dxy !== null ? tech.macro_pulse.dxy.toFixed(2) : "—"}
          </p>
        </div>

        <div className="rounded-xl border border-stone-200/80 bg-stone-50/70 px-3 py-2.5 dark:border-white/[0.07] dark:bg-[#090D13]">
          <p className="text-[10px] font-semibold uppercase text-stone-500 dark:text-zinc-400">
            10Y Real Yield
          </p>
          <p className="mt-1 font-mono-num text-sm font-bold text-stone-900 dark:text-white">
            {tech.macro_pulse.real_yield_10y_pct !== null
              ? `${tech.macro_pulse.real_yield_10y_pct.toFixed(2)}%`
              : "—"}
          </p>
        </div>

        <div className="rounded-xl border border-stone-200/80 bg-stone-50/70 px-3 py-2.5 dark:border-white/[0.07] dark:bg-[#090D13]">
          <p className="text-[10px] font-semibold uppercase text-stone-500 dark:text-zinc-400">
            Fear Index (VIX)
          </p>
          <p className="mt-1 font-mono-num text-sm font-bold text-stone-900 dark:text-white">
            {tech.macro_pulse.vix !== null ? tech.macro_pulse.vix.toFixed(2) : "—"}
          </p>
        </div>

        <div className="rounded-xl border border-stone-200/80 bg-stone-50/70 px-3 py-2.5 dark:border-white/[0.07] dark:bg-[#090D13]">
          <p className="text-[10px] font-semibold uppercase text-stone-500 dark:text-zinc-400">
            Gold / Silver
          </p>
          <p className="mt-1 font-mono-num text-sm font-bold text-stone-900 dark:text-white">
            {tech.macro_pulse.gold_silver_ratio !== null
              ? `${tech.macro_pulse.gold_silver_ratio.toFixed(1)}x`
              : "—"}
          </p>
        </div>

        <div className="rounded-xl border border-stone-200/80 bg-stone-50/70 px-3 py-2.5 dark:border-white/[0.07] dark:bg-[#090D13]">
          <p className="text-[10px] font-semibold uppercase text-stone-500 dark:text-zinc-400">
            India ETF Spread
          </p>
          <p className="mt-1 font-mono-num text-sm font-bold text-stone-900 dark:text-white">
            {tech.macro_pulse.etf_spread_5d_pct !== null
              ? `${tech.macro_pulse.etf_spread_5d_pct >= 0 ? "+" : ""}${tech.macro_pulse.etf_spread_5d_pct.toFixed(2)}%`
              : "—"}
          </p>
        </div>

        <div className="rounded-xl border border-stone-200/80 bg-stone-50/70 px-3 py-2.5 dark:border-white/[0.07] dark:bg-[#090D13]">
          <p className="text-[10px] font-semibold uppercase text-stone-500 dark:text-zinc-400">
            1D Band / 30D Err
          </p>
          <p className="mt-1 font-mono-num text-xs font-bold text-stone-900 dark:text-white">
            {(bands1d.likely_low * 100).toFixed(2)}%..+{(bands1d.likely_high * 100).toFixed(2)}%
          </p>
          <p className="font-mono-num text-[10px] text-stone-500 dark:text-zinc-400">
            {bands7d ? `7D: ${(bands7d.likely_low * 100).toFixed(1)}%..+${(bands7d.likely_high * 100).toFixed(1)}%` : ""}{" "}
            {scorecard?.avg_error_inr_10g ? `· Avg ±${formatInr(scorecard.avg_error_inr_10g)}` : ""}
          </p>
        </div>
      </div>
    </section>
  );
}
