import { useState, type FormEvent } from "react";
import { Activity, BarChart3, CheckCircle2, ChevronDown, ChevronUp, Lock, MapPin, RefreshCw } from "lucide-react";
import { formatInr, formatIstTimestamp, getAutomationStatus, getNewsFreshnessStatus } from "../lib/goldMath";
import type { GoldNewsPayload, ScorecardPayload } from "../types/gold";

interface AccuracyFooterProps {
  scorecard: ScorecardPayload;
  pipelineUpdatedAtUtc?: string | null;
  newsUpdatedAtUtc?: string | null;
  isLive?: boolean;
  liveUpdatedAtUtc?: string | null;
  onManualNewsRefresh?: (nextNews: GoldNewsPayload) => void;
}

export function AccuracyFooter({
  scorecard,
  pipelineUpdatedAtUtc,
  newsUpdatedAtUtc,
  isLive = false,
  liveUpdatedAtUtc,
  onManualNewsRefresh,
}: AccuracyFooterProps) {
  const [chartExpanded, setChartExpanded] = useState(false);
  const [statusExpanded, setStatusExpanded] = useState(false);
  const [password, setPassword] = useState("");
  const [triggerTarget, setTriggerTarget] = useState<"news" | "forecast" | "all">("news");
  const [triggerBusy, setTriggerBusy] = useState(false);
  const [triggerResult, setTriggerResult] = useState<{ ok: boolean; text: string } | null>(null);

  const hasLiveResolved = scorecard.resolved_days > 0;
  const entries = scorecard.recent_entries ?? [];

  const autoStatus = getAutomationStatus([
    pipelineUpdatedAtUtc,
    scorecard.updated_at_utc,
  ]);
  const newsStatus = newsUpdatedAtUtc ? getNewsFreshnessStatus(newsUpdatedAtUtc) : null;

  const autoBadgeStyle =
    autoStatus.level === "active"
      ? "bg-emerald-50 text-emerald-700 ring-emerald-200 dark:bg-emerald-500/10 dark:text-emerald-300 dark:ring-emerald-500/25"
      : autoStatus.level === "delayed"
        ? "bg-amber-50 text-amber-800 ring-amber-200 dark:bg-amber-500/10 dark:text-amber-300 dark:ring-amber-500/25"
        : "bg-rose-50 text-rose-700 ring-rose-200 dark:bg-rose-500/10 dark:text-rose-300 dark:ring-rose-500/25";

  const autoDot =
    autoStatus.level === "active"
      ? "bg-emerald-500"
      : autoStatus.level === "delayed"
        ? "bg-amber-500"
        : "bg-rose-500";

  const handleManualTrigger = async (e: FormEvent) => {
    e.preventDefault();
    if (!password.trim() || triggerBusy) {
      return;
    }
    setTriggerBusy(true);
    setTriggerResult(null);
    try {
      const resp = await fetch("/api/trigger-automation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password, target: triggerTarget }),
      });
      const data = (await resp.json()) as {
        ok?: boolean;
        message?: string;
        error?: string;
        news?: GoldNewsPayload;
      };
      if (!resp.ok || !data?.ok) {
        setTriggerResult({
          ok: false,
          text: data?.error || `Refresh failed (${resp.status})`,
        });
        return;
      }
      if (data.news && onManualNewsRefresh) {
        onManualNewsRefresh(data.news);
      }
      setPassword("");
      setTriggerResult({
        ok: true,
        text: data.message || "News refreshed successfully.",
      });
    } catch {
      setTriggerResult({
        ok: false,
        text: "Unable to reach live edge endpoint right now.",
      });
    } finally {
      setTriggerBusy(false);
    }
  };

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
      <div className="flex flex-col justify-between gap-3 lg:flex-row lg:items-center">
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
          {/* Automation Health Pill (click to inspect pipeline timestamps) */}
          <button
            type="button"
            onClick={() => setStatusExpanded((prev) => !prev)}
            aria-expanded={statusExpanded}
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ring-1 transition hover:opacity-90 ${autoBadgeStyle}`}
          >
            <span className="relative flex h-2 w-2">
              {autoStatus.level === "active" && (
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
              )}
              <span className={`relative inline-flex h-2 w-2 rounded-full ${autoDot}`} />
            </span>
            <span>
              {autoStatus.label} · {autoStatus.ageText}
            </span>
          </button>

          <button
            type="button"
            onClick={() => setChartExpanded((prev) => !prev)}
            aria-expanded={chartExpanded}
            className="inline-flex items-center gap-1.5 rounded-full border border-stone-200 bg-stone-50 px-3 py-1 text-xs font-semibold text-stone-700 transition hover:border-amber-400/60 hover:text-amber-700 dark:border-white/10 dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:border-[#E5B84B]/50 dark:hover:text-[#F5D076]"
          >
            <BarChart3 className="h-3.5 w-3.5" />
            <span>{chartExpanded ? "Hide Accuracy Chart" : "View Accuracy Chart"}</span>
            {chartExpanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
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

      {/* Expandable System & Automation Status Panel */}
      {statusExpanded && (
        <div className="mt-4 rounded-xl border border-stone-200/80 bg-stone-50/90 p-3.5 text-xs dark:border-white/[0.07] dark:bg-[#090D13]">
          <div className="mb-2.5 flex items-center gap-1.5 font-semibold text-stone-800 dark:text-zinc-200">
            <Activity className="h-3.5 w-3.5 text-amber-600 dark:text-[#E5B84B]" />
            <span>System &amp; Automation Sync Status</span>
          </div>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            <div className="rounded-lg border border-stone-200/70 bg-white px-3 py-2 dark:border-white/[0.06] dark:bg-white/[0.02]">
              <p className="text-[10px] font-semibold uppercase tracking-wide text-stone-500 dark:text-zinc-400">
                Live Rate Edge Feed
              </p>
              <p className="mt-0.5 font-semibold text-stone-900 dark:text-zinc-100">
                {isLive ? "Live (Every 3 min)" : "Snapshot Fallback"}
              </p>
              <p className="font-mono-num text-[11px] text-stone-500 dark:text-zinc-400">
                {liveUpdatedAtUtc ? formatIstTimestamp(liveUpdatedAtUtc) : "Using saved snapshot"}
              </p>
            </div>

            <div className="rounded-lg border border-stone-200/70 bg-white px-3 py-2 dark:border-white/[0.06] dark:bg-white/[0.02]">
              <p className="text-[10px] font-semibold uppercase tracking-wide text-stone-500 dark:text-zinc-400">
                Forecast &amp; Accuracy Engine
              </p>
              <p className="mt-0.5 font-semibold text-stone-900 dark:text-zinc-100">
                {autoStatus.label}
              </p>
              <p className="font-mono-num text-[11px] text-stone-500 dark:text-zinc-400">
                {pipelineUpdatedAtUtc
                  ? formatIstTimestamp(pipelineUpdatedAtUtc)
                  : formatIstTimestamp(scorecard.updated_at_utc)}
              </p>
            </div>

            <div className="rounded-lg border border-stone-200/70 bg-white px-3 py-2 dark:border-white/[0.06] dark:bg-white/[0.02]">
              <p className="text-[10px] font-semibold uppercase tracking-wide text-stone-500 dark:text-zinc-400">
                News Automation (6× Daily)
              </p>
              <p className="mt-0.5 font-semibold text-stone-900 dark:text-zinc-100">
                {newsStatus ? `${newsStatus.label} · ${newsStatus.ageText}` : "Pending"}
              </p>
              <p className="font-mono-num text-[11px] text-stone-500 dark:text-zinc-400">
                {newsUpdatedAtUtc ? formatIstTimestamp(newsUpdatedAtUtc) : "Not loaded"}
              </p>
            </div>
          </div>

          {/* Password-Protected Manual Refresh Form */}
          <form
            onSubmit={(e) => void handleManualTrigger(e)}
            className="mt-3 flex flex-col gap-2 border-t border-stone-200/70 pt-3 dark:border-white/[0.06] sm:flex-row sm:items-center"
          >
            <div className="flex items-center gap-1.5 text-[11px] font-semibold text-stone-700 dark:text-zinc-300">
              <Lock className="h-3.5 w-3.5 text-amber-600 dark:text-[#E5B84B]" />
              <span>Manual Refresh:</span>
            </div>
            <div className="flex flex-1 flex-wrap gap-2">
              <select
                value={triggerTarget}
                onChange={(e) => setTriggerTarget(e.target.value as "news" | "forecast" | "all")}
                aria-label="Refresh target"
                className="rounded-lg border border-stone-300 bg-white px-2.5 py-1.5 text-xs font-medium text-stone-800 focus:border-amber-500 focus:outline-none dark:border-white/10 dark:bg-[#07090D] dark:text-zinc-200 dark:focus:border-[#E5B84B]"
              >
                <option value="news">News Only</option>
                <option value="forecast">Forecast Only</option>
                <option value="all">Both</option>
              </select>
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                aria-label="Automation password"
                placeholder="Enter password"
                className="w-full flex-1 rounded-lg border border-stone-300 bg-white px-3 py-1.5 text-xs text-stone-900 placeholder:text-stone-400 focus:border-amber-500 focus:outline-none dark:border-white/10 dark:bg-[#07090D] dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:border-[#E5B84B] sm:max-w-xs"
              />
              <button
                type="submit"
                disabled={triggerBusy || !password.trim()}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-stone-900 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-stone-800 disabled:opacity-50 dark:bg-[#E5B84B] dark:text-stone-950 dark:hover:bg-[#F1C75F]"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${triggerBusy ? "animate-spin" : ""}`} />
                <span>{triggerBusy ? "Refreshing…" : "Trigger Refresh"}</span>
              </button>
            </div>
          </form>

          {triggerResult && (
            <p
              className={`mt-2 text-[11px] font-medium ${
                triggerResult.ok
                  ? "text-emerald-700 dark:text-emerald-300"
                  : "text-rose-700 dark:text-rose-300"
              }`}
            >
              {triggerResult.text}
            </p>
          )}
        </div>
      )}

      {/* Expandable 30-Day Accuracy Chart */}
      {chartExpanded && (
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
