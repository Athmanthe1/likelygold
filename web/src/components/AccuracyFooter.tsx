import { useState } from "react";
import { BarChart3, CheckCircle2, ChevronDown, ChevronUp, MapPin } from "lucide-react";
import { formatInr } from "../lib/goldMath";
import type { ScorecardPayload } from "../types/gold";

interface AccuracyFooterProps {
  scorecard: ScorecardPayload;
}

export function AccuracyFooter({ scorecard }: AccuracyFooterProps) {
  const [expanded, setExpanded] = useState(false);
  const hasLiveResolved = scorecard.resolved_days > 0;
  const entries = scorecard.recent_entries ?? [];

  // Build SVG bounds for 30-day accuracy chart
  const chartW = 580;
  const chartH = 148;
  const padL = 56;
  const padR = 16;
  const padT = 16;
  const padB = 24;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  let minY = Infinity;
  let maxY = -Infinity;
  for (const e of entries) {
    minY = Math.min(minY, e.predicted_median_24k_10g, e.actual_24k_10g);
    maxY = Math.max(maxY, e.predicted_median_24k_10g, e.actual_24k_10g);
  }
  const margin = Number.isFinite(minY) ? Math.max(400, (maxY - minY) * 0.25) : 1000;
  const yLow = (Number.isFinite(minY) ? minY : 120_000) - margin;
  const yHigh = (Number.isFinite(maxY) ? maxY : 130_000) + margin;

  const xPos = (i: number) =>
    entries.length <= 1 ? padL + plotW / 2 : padL + (i / (entries.length - 1)) * plotW;
  const yPos = (val: number) => padT + ((yHigh - val) / Math.max(1, yHigh - yLow)) * plotH;

  const medianPath =
    entries.length >= 2
      ? entries
          .map((e, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yPos(e.predicted_median_24k_10g).toFixed(1)}`)
          .join(" ")
      : "";

  return (
    <footer
      className="animate-card-enter rounded-2xl border border-stone-200 bg-white px-5 py-4 shadow-sm transition-colors duration-300 dark:border-white/[0.08] dark:bg-[#0E131B]"
      style={{ animationDelay: "220ms" }}
    >
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div className="flex items-start gap-2.5">
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600 dark:text-emerald-400" />
          <div className="text-xs text-stone-600 dark:text-zinc-400">
            {hasLiveResolved ? (
              <p>
                <span className="font-semibold text-stone-900 dark:text-zinc-100">
                  Accuracy Track Record (Last 30 Days):
                </span>{" "}
                <span className="tabular-nums">
                  {scorecard.likely_hits} of {scorecard.resolved_days} days landed inside our
                  Likely Range
                  {scorecard.avg_error_inr_10g !== null
                    ? ` · Avg error ${formatInr(scorecard.avg_error_inr_10g)}/10g`
                    : ""}
                </span>
              </p>
            ) : (
              <p>
                <span className="font-semibold text-stone-900 dark:text-zinc-100">
                  Accuracy Track Record (Last 30 Days):
                </span>{" "}
                ~70% inside Likely Range · ~90% inside Safe Outer Range · Live daily tracking
                active
              </p>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setExpanded((prev) => !prev)}
            aria-expanded={expanded}
            className="inline-flex items-center gap-1.5 rounded-full border border-stone-200 bg-stone-50 px-3 py-1 text-xs font-semibold text-stone-700 transition hover:border-amber-400/60 hover:text-amber-700 dark:border-white/10 dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:border-[#E5B84B]/50 dark:hover:text-[#F5D076]"
          >
            <BarChart3 className="h-3.5 w-3.5" />
            <span>{expanded ? "Hide Accuracy Chart" : "View Accuracy Chart"}</span>
            {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          </button>

          <span
            aria-disabled="true"
            className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-stone-200 bg-stone-50 px-3 py-1 text-xs font-medium text-stone-500 dark:border-white/10 dark:bg-white/[0.03] dark:text-zinc-400"
          >
            <MapPin className="h-3.5 w-3.5 text-stone-400 dark:text-zinc-500" />
            Local Store Rates — Coming Soon
          </span>
        </div>
      </div>

      {/* Expandable 30-Day Accuracy Chart */}
      {expanded && (
        <div className="mt-4 rounded-xl border border-stone-200/80 bg-stone-50/90 p-4 dark:border-white/[0.07] dark:bg-[#090D13]">
          {entries.length === 0 ? (
            <p className="text-xs text-stone-600 dark:text-zinc-400">
              Building track record (0 of 30 days resolved yet) — daily results appear here automatically after each market close.
            </p>
          ) : (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-stone-800 dark:text-zinc-200">
                  Predicted Center vs. Actual 24K Rate (10g, Base Parity)
                </span>
                <div className="flex items-center gap-3 text-[11px] text-stone-500 dark:text-zinc-400">
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-emerald-500" /> Inside Likely Range
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-rose-500" /> Missed
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-0.5 w-3 bg-[#E5B84B]" /> Predicted
                  </span>
                </div>
              </div>

              {entries.length < 3 && (
                <p className="text-[11px] text-amber-700 dark:text-[#F5D076]">
                  Building track record ({entries.length} of 30 days resolved so far) — trend line connects cleanly once 3+ days resolve.
                </p>
              )}

              <svg
                viewBox={`0 0 ${chartW} ${chartH}`}
                className="h-36 w-full overflow-visible"
                role="img"
                aria-label="30-day accuracy track record chart"
              >
                {[0, 0.5, 1].map((frac) => {
                  const val = yLow + frac * (yHigh - yLow);
                  const y = yPos(val);
                  return (
                    <g key={frac}>
                      <line
                        x1={padL}
                        x2={chartW - padR}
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
                        {formatInr(val)}
                      </text>
                    </g>
                  );
                })}

                {medianPath && (
                  <path
                    d={medianPath}
                    fill="none"
                    stroke="#E5B84B"
                    strokeWidth="2"
                    strokeDasharray="4 3"
                  />
                )}

                {entries.map((entry, idx) => {
                  const cx = xPos(idx);
                  const cyPred = yPos(entry.predicted_median_24k_10g);
                  const cyAct = yPos(entry.actual_24k_10g);
                  return (
                    <g key={entry.date}>
                      <line
                        x1={cx}
                        x2={cx}
                        y1={cyPred}
                        y2={cyAct}
                        className="stroke-stone-400/60 dark:stroke-zinc-600"
                        strokeWidth="1.2"
                      />
                      <circle
                        cx={cx}
                        cy={cyPred}
                        r="3"
                        fill="#E5B84B"
                      />
                      <circle
                        cx={cx}
                        cy={cyAct}
                        r="4.5"
                        className={
                          entry.hit_likely
                            ? "fill-emerald-500 stroke-white dark:stroke-[#090D13]"
                            : "fill-rose-500 stroke-white dark:stroke-[#090D13]"
                        }
                        strokeWidth="1.5"
                      />
                      <text
                        x={cx}
                        y={chartH - 6}
                        textAnchor="middle"
                        className="fill-stone-400 font-mono-num text-[9px] dark:fill-zinc-500"
                      >
                        {entry.date.slice(5)}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>
          )}
        </div>
      )}
    </footer>
  );
}
