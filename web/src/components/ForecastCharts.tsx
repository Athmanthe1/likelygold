import { useId, useMemo, useState } from "react";
import {
  buildDistributionCurve,
  buildSevenDayFanSeries,
  formatInr,
  formatIstShortDate,
} from "../lib/goldMath";
import type { ForecastHorizon, PriceBand } from "../types/gold";

interface ForecastChartsProps {
  horizon: ForecastHorizon;
  currentRate: number;
  band1d: PriceBand;
  band7d?: PriceBand;
  cdf101: number[];
  dailyPath7d?: Array<{ day: number; date: string; band: PriceBand }>;
}

export function ForecastCharts({
  horizon,
  currentRate,
  band1d,
  band7d,
  cdf101,
  dailyPath7d,
}: ForecastChartsProps) {
  const uid = useId().replace(/:/g, "");
  const [activeDay, setActiveDay] = useState<number>(7);

  const fanSeries = useMemo(() => {
    if (horizon !== "7d" || !band7d) {
      return [];
    }
    return buildSevenDayFanSeries(currentRate, band1d, band7d, dailyPath7d);
  }, [horizon, currentRate, band1d, band7d, dailyPath7d]);

  const distCurve = useMemo(
    () => buildDistributionCurve(currentRate, cdf101, 30),
    [currentRate, cdf101]
  );

  // Fan Chart SVG coordinates
  const fanWidth = 620;
  const fanHeight = 210;
  const padL = 62;
  const padR = 16;
  const padT = 18;
  const padB = 30;
  const plotW = fanWidth - padL - padR;
  const plotH = fanHeight - padT - padB;

  const fanBounds = useMemo(() => {
    if (fanSeries.length === 0) {
      return { minY: 0, maxY: 1 };
    }
    let minY = Infinity;
    let maxY = -Infinity;
    for (const pt of fanSeries) {
      if (pt.safeLow < minY) minY = pt.safeLow;
      if (pt.safeHigh > maxY) maxY = pt.safeHigh;
    }
    const margin = Math.max(1, (maxY - minY) * 0.12);
    return { minY: minY - margin, maxY: maxY + margin };
  }, [fanSeries]);

  const xForDay = (day: number) => padL + (day / 7) * plotW;
  const yForPrice = (price: number) => {
    const span = Math.max(1, fanBounds.maxY - fanBounds.minY);
    return padT + ((fanBounds.maxY - price) / span) * plotH;
  };

  const safeAreaPath = useMemo(() => {
    if (fanSeries.length === 0) return "";
    const top = fanSeries.map((p, i) => `${i === 0 ? "M" : "L"}${xForDay(p.day).toFixed(1)},${yForPrice(p.safeHigh).toFixed(1)}`).join(" ");
    const bot = [...fanSeries]
      .reverse()
      .map((p) => `L${xForDay(p.day).toFixed(1)},${yForPrice(p.safeLow).toFixed(1)}`)
      .join(" ");
    return `${top} ${bot} Z`;
  }, [fanSeries, fanBounds]);

  const likelyAreaPath = useMemo(() => {
    if (fanSeries.length === 0) return "";
    const top = fanSeries.map((p, i) => `${i === 0 ? "M" : "L"}${xForDay(p.day).toFixed(1)},${yForPrice(p.likelyHigh).toFixed(1)}`).join(" ");
    const bot = [...fanSeries]
      .reverse()
      .map((p) => `L${xForDay(p.day).toFixed(1)},${yForPrice(p.likelyLow).toFixed(1)}`)
      .join(" ");
    return `${top} ${bot} Z`;
  }, [fanSeries, fanBounds]);

  const medianLinePath = useMemo(() => {
    if (fanSeries.length === 0) return "";
    return fanSeries
      .map((p, i) => `${i === 0 ? "M" : "L"}${xForDay(p.day).toFixed(1)},${yForPrice(p.median).toFixed(1)}`)
      .join(" ");
  }, [fanSeries, fanBounds]);

  const selectedFanPoint =
    fanSeries.find((pt) => pt.day === activeDay) ?? fanSeries[fanSeries.length - 1];

  // Distribution Curve SVG coordinates
  const distW = 620;
  const distH = 112;
  const dPadL = 16;
  const dPadR = 16;
  const dPadT = 16;
  const dPadB = 24;
  const dPlotW = distW - dPadL - dPadR;
  const dPlotH = distH - dPadT - dPadB;

  const distMinP = distCurve[0]?.price ?? currentRate * 0.98;
  const distMaxP = distCurve[distCurve.length - 1]?.price ?? currentRate * 1.02;
  const distSpan = Math.max(1, distMaxP - distMinP);
  const xDist = (p: number) => dPadL + ((p - distMinP) / distSpan) * dPlotW;
  const yDist = (d: number) => dPadT + (1 - d) * dPlotH;

  const distLinePath = useMemo(() => {
    if (distCurve.length === 0) return "";
    return distCurve
      .map((pt, i) => `${i === 0 ? "M" : "L"}${xDist(pt.price).toFixed(1)},${yDist(pt.density).toFixed(1)}`)
      .join(" ");
  }, [distCurve, distMinP, distSpan]);

  const distAreaPath = useMemo(() => {
    if (distCurve.length === 0) return "";
    const baseY = (dPadT + dPlotH).toFixed(1);
    const firstX = xDist(distCurve[0].price).toFixed(1);
    const lastX = xDist(distCurve[distCurve.length - 1].price).toFixed(1);
    return `${distLinePath} L${lastX},${baseY} L${firstX},${baseY} Z`;
  }, [distLinePath, distCurve, distMinP, distSpan]);

  const activeBand = horizon === "7d" && band7d ? band7d : band1d;
  const likelyLeftX = Math.max(dPadL, Math.min(distW - dPadR, xDist(activeBand.likely_low)));
  const likelyRightX = Math.max(likelyLeftX, Math.min(distW - dPadR, xDist(activeBand.likely_high)));
  const nowDistX = Math.max(dPadL, Math.min(distW - dPadR, xDist(currentRate)));

  return (
    <div className="mt-5 space-y-4">
      {/* 7-Day Price Fan Chart */}
      {horizon === "7d" && fanSeries.length > 0 && selectedFanPoint && (
        <div className="rounded-xl border border-stone-200/80 bg-stone-50/90 p-3.5 dark:border-white/[0.08] dark:bg-[#0B1017] sm:p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-bold uppercase tracking-wider text-stone-700 dark:text-zinc-200">
                7-Day Outlook Cone
              </h3>
              <p className="text-[11px] text-stone-500 dark:text-zinc-400">
                Hover or tap any day to inspect expected price bounds
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 rounded-lg border border-stone-200/80 bg-white px-2.5 py-1.5 text-[11px] dark:border-white/[0.08] dark:bg-white/[0.04]">
              <span className="font-bold text-amber-700 dark:text-[#F5D076]">
                {selectedFanPoint.label}
              </span>
              <span className="text-stone-400 dark:text-zinc-600">|</span>
              <span className="text-stone-600 dark:text-zinc-300">
                Likely:{" "}
                <strong className="font-mono-num text-stone-900 dark:text-white">
                  {formatInr(selectedFanPoint.likelyLow)} – {formatInr(selectedFanPoint.likelyHigh)}
                </strong>
              </span>
              <span className="hidden text-stone-400 dark:text-zinc-600 sm:inline">|</span>
              <span className="hidden text-stone-500 dark:text-zinc-400 sm:inline">
                Safe:{" "}
                <span className="font-mono-num">
                  {formatInr(selectedFanPoint.safeLow)} – {formatInr(selectedFanPoint.safeHigh)}
                </span>
              </span>
            </div>
          </div>

          <svg
            viewBox={`0 0 ${fanWidth} ${fanHeight}`}
            className="h-48 w-full overflow-visible sm:h-52"
            role="img"
            aria-label="7-day gold price range chart"
          >
            <defs>
              <linearGradient id={`safeGrad-${uid}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#E5B84B" stopOpacity="0.18" />
                <stop offset="100%" stopColor="#E5B84B" stopOpacity="0.04" />
              </linearGradient>
              <linearGradient id={`likelyGrad-${uid}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#E5B84B" stopOpacity="0.42" />
                <stop offset="100%" stopColor="#E5B84B" stopOpacity="0.14" />
              </linearGradient>
            </defs>

            {/* Horizontal price grid lines */}
            {[0, 0.5, 1].map((frac) => {
              const priceVal = fanBounds.minY + frac * (fanBounds.maxY - fanBounds.minY);
              const y = yForPrice(priceVal);
              return (
                <g key={frac}>
                  <line
                    x1={padL}
                    x2={fanWidth - padR}
                    y1={y}
                    y2={y}
                    className="stroke-stone-200 dark:stroke-white/[0.08]"
                    strokeDasharray="3 4"
                  />
                  <text
                    x={padL - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    className="fill-stone-400 font-mono-num text-[10px] dark:fill-zinc-500"
                  >
                    {formatInr(priceVal)}
                  </text>
                </g>
              );
            })}

            {/* Current price baseline */}
            <line
              x1={padL}
              x2={fanWidth - padR}
              y1={yForPrice(currentRate)}
              y2={yForPrice(currentRate)}
              className="stroke-stone-400/70 dark:stroke-zinc-500/60"
              strokeDasharray="2 3"
            />

            {/* Safe Outer Cone & Inner Likely Cone */}
            <path d={safeAreaPath} fill={`url(#safeGrad-${uid})`} />
            <path d={likelyAreaPath} fill={`url(#likelyGrad-${uid})`} />

            {/* Median center path */}
            <path
              d={medianLinePath}
              fill="none"
              stroke="#E5B84B"
              strokeWidth="2.5"
              strokeLinecap="round"
              className="animate-path-draw"
            />

            {/* Active Day Crosshair & Dots */}
            <line
              x1={xForDay(selectedFanPoint.day)}
              x2={xForDay(selectedFanPoint.day)}
              y1={padT}
              y2={fanHeight - padB}
              className="stroke-amber-500/50 dark:stroke-[#E5B84B]/45"
              strokeWidth="1.2"
            />
            <circle
              cx={xForDay(selectedFanPoint.day)}
              cy={yForPrice(selectedFanPoint.likelyHigh)}
              r="3.5"
              className="fill-amber-400 stroke-white dark:fill-[#F5D076] dark:stroke-[#0B1017]"
              strokeWidth="1.5"
            />
            <circle
              cx={xForDay(selectedFanPoint.day)}
              cy={yForPrice(selectedFanPoint.median)}
              r="4.5"
              className="fill-amber-500 stroke-white dark:fill-[#E5B84B] dark:stroke-[#0B1017]"
              strokeWidth="2"
            />
            <circle
              cx={xForDay(selectedFanPoint.day)}
              cy={yForPrice(selectedFanPoint.likelyLow)}
              r="3.5"
              className="fill-amber-400 stroke-white dark:fill-[#F5D076] dark:stroke-[#0B1017]"
              strokeWidth="1.5"
            />

            {/* X-axis labels & interactive hover hit targets */}
            {fanSeries.map((pt) => {
              const cx = xForDay(pt.day);
              const hitW = plotW / 7;
              return (
                <g key={pt.day}>
                  <text
                    x={cx}
                    y={fanHeight - 8}
                    textAnchor="middle"
                    className={`text-[10px] font-medium transition-colors ${
                      pt.day === selectedFanPoint.day
                        ? "fill-amber-700 font-bold dark:fill-[#F5D076]"
                        : "fill-stone-400 dark:fill-zinc-500"
                    }`}
                  >
                    {pt.day === 0 ? "Now" : `D${pt.day}`}
                  </text>
                  <rect
                    x={cx - hitW / 2}
                    y={padT}
                    width={hitW}
                    height={plotH + 22}
                    fill="transparent"
                    className="cursor-pointer"
                    onMouseEnter={() => setActiveDay(pt.day)}
                    onClick={() => setActiveDay(pt.day)}
                  />
                </g>
              );
            })}
          </svg>

          {/* Day-by-Day 7-Day Price Forecast Strip */}
          <div className="mt-3 border-t border-stone-200/80 pt-3 dark:border-white/[0.08]">
            <div className="mb-2 flex items-center justify-between text-[11px]">
              <span className="font-semibold uppercase tracking-wider text-stone-600 dark:text-zinc-300">
                Day-by-Day Expected Price (Next 7 Days)
              </span>
              <span className="text-stone-500 dark:text-zinc-400">
                Tap any day to highlight
              </span>
            </div>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
              {fanSeries
                .filter((pt) => pt.day >= 1)
                .map((pt) => {
                  const isSelected = pt.day === selectedFanPoint.day;
                  const diff = pt.median - currentRate;
                  const diffSign = diff >= 0 ? "+" : "-";
                  return (
                    <button
                      key={pt.day}
                      type="button"
                      onClick={() => setActiveDay(pt.day)}
                      className={`rounded-lg border px-2.5 py-2 text-left transition-all ${
                        isSelected
                          ? "border-amber-400 bg-amber-50/90 ring-1 ring-amber-400/50 dark:border-[#E5B84B]/60 dark:bg-[#E5B84B]/12 dark:ring-[#E5B84B]/30"
                          : "border-stone-200/80 bg-white hover:border-amber-300 dark:border-white/[0.08] dark:bg-white/[0.03] dark:hover:border-white/20"
                      }`}
                    >
                      <div className="flex items-center justify-between text-[10px]">
                        <span className="font-bold text-stone-700 dark:text-zinc-200">
                          {pt.label}
                        </span>
                        {pt.date && (
                          <span className="text-stone-400 dark:text-zinc-500">
                            {formatIstShortDate(pt.date)}
                          </span>
                        )}
                      </div>
                      <p className="mt-0.5 font-mono-num text-xs font-bold text-stone-900 dark:text-white">
                        {formatInr(pt.median)}
                      </p>
                      <p
                        className={`font-mono-num text-[10px] font-semibold ${
                          diff >= 0
                            ? "text-emerald-700 dark:text-emerald-400"
                            : "text-rose-700 dark:text-rose-400"
                        }`}
                      >
                        {diffSign}
                        {formatInr(Math.abs(diff))}
                      </p>
                      <p className="mt-1 font-mono-num text-[10px] text-stone-500 dark:text-zinc-400">
                        {formatInr(pt.likelyLow)} – {formatInr(pt.likelyHigh)}
                      </p>
                    </button>
                  );
                })}
            </div>
          </div>
        </div>
      )}

      {/* Real-Data Outcome Density Spark Curve */}
      {distCurve.length > 0 && (
        <div className="rounded-xl border border-stone-200/80 bg-stone-50/80 p-3.5 dark:border-white/[0.07] dark:bg-[#0B1017]/80 sm:px-4 sm:py-3">
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-stone-500 dark:text-zinc-400">
              Where {horizon === "7d" ? "7-Day" : "Tomorrow's"} Prices Cluster Most
            </span>
            <span className="font-mono-num text-[11px] font-semibold text-stone-700 dark:text-zinc-300">
              Center: {formatInr(activeBand.median)}
            </span>
          </div>

          <svg
            viewBox={`0 0 ${distW} ${distH}`}
            className="h-24 w-full overflow-visible"
            role="img"
            aria-label="Expected price clustering curve"
          >
            <defs>
              <linearGradient id={`distGrad-${uid}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#E5B84B" stopOpacity="0.45" />
                <stop offset="100%" stopColor="#E5B84B" stopOpacity="0.03" />
              </linearGradient>
              <clipPath id={`likelyClip-${uid}`}>
                <rect
                  x={likelyLeftX}
                  y={0}
                  width={Math.max(2, likelyRightX - likelyLeftX)}
                  height={distH}
                />
              </clipPath>
            </defs>

            {/* Full outer curve (muted) */}
            <path
              d={distAreaPath}
              className="fill-stone-300/45 dark:fill-white/[0.07]"
            />

            {/* Likely Range highlighted region */}
            <path
              d={distAreaPath}
              fill={`url(#distGrad-${uid})`}
              clipPath={`url(#likelyClip-${uid})`}
            />

            {/* Smooth top stroke */}
            <path
              d={distLinePath}
              fill="none"
              stroke="#E5B84B"
              strokeWidth="2"
              strokeLinecap="round"
            />

            {/* Now rate vertical reference */}
            <line
              x1={nowDistX}
              x2={nowDistX}
              y1={dPadT - 4}
              y2={dPadT + dPlotH}
              className="stroke-stone-700 dark:stroke-zinc-200"
              strokeWidth="1.4"
              strokeDasharray="2 2"
            />
            <text
              x={nowDistX}
              y={dPadT - 6}
              textAnchor="middle"
              className="fill-stone-700 text-[9px] font-bold uppercase dark:fill-zinc-200"
            >
              Now
            </text>

            {/* Axis Price Anchors */}
            <text
              x={dPadL}
              y={distH - 5}
              textAnchor="start"
              className="fill-stone-400 font-mono-num text-[10px] dark:fill-zinc-500"
            >
              {formatInr(activeBand.safe_low)}
            </text>
            <text
              x={distW / 2}
              y={distH - 5}
              textAnchor="middle"
              className="fill-amber-700 font-mono-num text-[10px] font-semibold dark:fill-[#F5D076]"
            >
              Likely: {formatInr(activeBand.likely_low)} – {formatInr(activeBand.likely_high)}
            </text>
            <text
              x={distW - dPadR}
              y={distH - 5}
              textAnchor="end"
              className="fill-stone-400 font-mono-num text-[10px] dark:fill-zinc-500"
            >
              {formatInr(activeBand.safe_high)}
            </text>
          </svg>
        </div>
      )}
    </div>
  );
}
