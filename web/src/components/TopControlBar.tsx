import { useEffect, useState, type MouseEvent } from "react";
import { Moon, RefreshCw, Sun } from "lucide-react";
import { formatIstLiveClock, formatIstTimestamp, isIstWeekend } from "../lib/goldMath";
import type { ThemeMode } from "../hooks/useTheme";
import type { Purity, TaxMode, ViewMode, WeightUnit } from "../types/gold";
import { LogoMark } from "./LogoMark";

interface TopControlBarProps {
  purity: Purity;
  onPurityChange: (p: Purity) => void;
  unit: WeightUnit;
  onUnitChange: (u: WeightUnit) => void;
  taxMode: TaxMode;
  onTaxModeChange: (t: TaxMode) => void;
  viewMode: ViewMode;
  onViewModeChange: (v: ViewMode) => void;
  updatedAtUtc: string | null;
  xauUsd: number;
  usdInr: number;
  isLive: boolean;
  isRefreshing: boolean;
  onRefresh: () => void;
  theme: ThemeMode;
  onToggleTheme: (origin: { clientX: number; clientY: number }) => void;
}

const PURITIES: Purity[] = ["24K", "22K", "18K"];
const UNITS: WeightUnit[] = ["10g", "1g"];

export function TopControlBar({
  purity,
  onPurityChange,
  unit,
  onUnitChange,
  taxMode,
  onTaxModeChange,
  viewMode,
  onViewModeChange,
  updatedAtUtc,
  xauUsd,
  usdInr,
  isLive,
  isRefreshing,
  onRefresh,
  theme,
  onToggleTheme,
}: TopControlBarProps) {
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);

  const weekendClosed = isIstWeekend(nowMs);
  const liveClockIst = formatIstLiveClock(nowMs);

  const handleThemeClick = (e: MouseEvent<HTMLButtonElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const clientX = e.clientX || rect.left + rect.width / 2;
    const clientY = e.clientY || rect.top + rect.height / 2;
    onToggleTheme({ clientX, clientY });
  };

  return (
    <header className="sticky top-0 z-30 border-b border-stone-200/85 bg-white/85 backdrop-blur-xl transition-colors duration-300 dark:border-white/[0.08] dark:bg-[#0A0E14]/88">
      <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 py-3 sm:px-6 lg:px-8">
        {/* Top Row: Brand + Global Ticker + Status + Theme + Refresh */}
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex items-center gap-3">
            <LogoMark size="sm" />
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-stone-900 dark:text-zinc-100 sm:text-lg">
                  Likely<span className="text-amber-600 dark:text-[#E5B84B]">Gold</span>
                </h1>
              </div>
              <p className="text-[11px] font-medium text-stone-500 dark:text-zinc-400">
                India gold rates · likely ranges, not guarantees
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Compact Desktop Global Market Strip */}
            <div className="hidden items-center gap-3 rounded-lg border border-stone-200/90 bg-stone-100/70 px-3 py-1.5 text-[11px] dark:border-white/[0.07] dark:bg-white/[0.03] md:flex">
              <span className="text-stone-500 dark:text-zinc-400">
                Global Gold{" "}
                <strong className="font-mono-num font-semibold text-stone-900 dark:text-zinc-100">
                  ${xauUsd.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                </strong>
              </span>
              <span className="h-3 w-px bg-stone-300 dark:bg-white/10" />
              <span className="text-stone-500 dark:text-zinc-400">
                USD/INR{" "}
                <strong className="font-mono-num font-semibold text-stone-900 dark:text-zinc-100">
                  ₹{usdInr.toFixed(2)}
                </strong>
              </span>
            </div>

            {/* Live Ticking IST Clock */}
            <span
              aria-label="Current Indian Standard Time"
              className="hidden items-center rounded-full border border-stone-200/80 bg-stone-100/80 px-2.5 py-1 font-mono-num text-[11px] font-medium text-stone-700 dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-300 sm:inline-flex"
            >
              {liveClockIst}
            </span>

            {/* Live / Snapshot / Weekend Closed Badge */}
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-semibold ring-1 transition-colors ${
                weekendClosed
                  ? "bg-amber-50 text-amber-800 ring-amber-200 dark:bg-amber-500/10 dark:text-amber-300 dark:ring-amber-500/25"
                  : isLive
                    ? "bg-emerald-50 text-emerald-700 ring-emerald-200 dark:bg-emerald-500/10 dark:text-emerald-300 dark:ring-emerald-500/25"
                    : "bg-stone-100 text-stone-600 ring-stone-200 dark:bg-white/[0.05] dark:text-zinc-300 dark:ring-white/10"
              }`}
            >
              <span className="relative flex h-2 w-2">
                {!weekendClosed && isLive && (
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                )}
                <span
                  className={`relative inline-flex h-2 w-2 rounded-full ${
                    weekendClosed
                      ? "bg-amber-500"
                      : isLive
                        ? "bg-emerald-500"
                        : "bg-amber-500 dark:bg-[#E5B84B]"
                  }`}
                />
              </span>
              <span className="tabular-nums">
                {weekendClosed
                  ? "Markets Closed (Weekend)"
                  : `${isLive ? "Live" : "Snapshot"}${updatedAtUtc ? ` · ${formatIstTimestamp(updatedAtUtc)}` : ""}`}
              </span>
            </span>

            {/* Cool Dark / Light Theme Toggle */}
            <button
              type="button"
              onClick={handleThemeClick}
              aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              className="group relative inline-flex h-8 w-8 items-center justify-center overflow-hidden rounded-lg border border-stone-200 bg-white text-stone-700 transition-all duration-300 hover:border-amber-400/60 hover:text-amber-600 active:scale-95 dark:border-white/10 dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:border-[#E5B84B]/50 dark:hover:text-[#F5D076]"
            >
              <Sun
                className={`absolute h-4 w-4 transition-all duration-500 ${
                  theme === "dark"
                    ? "rotate-0 scale-100 opacity-100"
                    : "rotate-90 scale-0 opacity-0"
                }`}
              />
              <Moon
                className={`absolute h-4 w-4 transition-all duration-500 ${
                  theme === "light"
                    ? "rotate-0 scale-100 opacity-100"
                    : "-rotate-90 scale-0 opacity-0"
                }`}
              />
            </button>

            {/* Refresh Button */}
            <button
              type="button"
              onClick={onRefresh}
              disabled={isRefreshing}
              aria-label="Refresh gold rates"
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-stone-200 bg-white text-stone-600 transition-all hover:border-stone-300 hover:bg-stone-50 hover:text-stone-900 active:scale-95 disabled:opacity-50 dark:border-white/10 dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:border-white/20 dark:hover:bg-white/[0.08] dark:hover:text-white"
            >
              <RefreshCw className={`h-4 w-4 ${isRefreshing ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>

        {/* Bottom Row: Segmented Financial Controls (Responsive scroll/wrap on mobile) */}
        <div className="flex flex-wrap items-center gap-2">
          {/* Purity Toggle */}
          <div
            role="group"
            aria-label="Gold purity"
            className="inline-flex rounded-lg border border-stone-200/80 bg-stone-100/90 p-0.5 dark:border-white/[0.08] dark:bg-white/[0.04]"
          >
            {PURITIES.map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => onPurityChange(p)}
                aria-pressed={purity === p}
                className={`rounded-md px-3 py-1 text-xs font-semibold transition-all duration-200 sm:text-sm ${
                  purity === p
                    ? "bg-white text-stone-900 shadow-xs dark:bg-[#E5B84B] dark:text-stone-950"
                    : "text-stone-600 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-100"
                }`}
              >
                {p}
              </button>
            ))}
          </div>

          {/* Unit Toggle */}
          <div
            role="group"
            aria-label="Weight unit"
            className="inline-flex rounded-lg border border-stone-200/80 bg-stone-100/90 p-0.5 dark:border-white/[0.08] dark:bg-white/[0.04]"
          >
            {UNITS.map((u) => (
              <button
                key={u}
                type="button"
                onClick={() => onUnitChange(u)}
                aria-pressed={unit === u}
                className={`rounded-md px-2.5 py-1 text-xs font-semibold transition-all duration-200 sm:text-sm ${
                  unit === u
                    ? "bg-white text-stone-900 shadow-xs dark:bg-white/15 dark:text-white"
                    : "text-stone-600 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-100"
                }`}
              >
                {u}
              </button>
            ))}
          </div>

          {/* GST Toggle */}
          <div
            role="group"
            aria-label="Tax setting"
            className="inline-flex rounded-lg border border-stone-200/80 bg-stone-100/90 p-0.5 dark:border-white/[0.08] dark:bg-white/[0.04]"
          >
            <button
              type="button"
              onClick={() => onTaxModeChange("with_gst")}
              aria-pressed={taxMode === "with_gst"}
              className={`rounded-md px-2.5 py-1 text-xs font-semibold transition-all duration-200 sm:text-sm ${
                taxMode === "with_gst"
                  ? "bg-white text-stone-900 shadow-xs dark:bg-white/15 dark:text-white"
                  : "text-stone-600 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-100"
              }`}
            >
              With 3% GST
            </button>
            <button
              type="button"
              onClick={() => onTaxModeChange("without_gst")}
              aria-pressed={taxMode === "without_gst"}
              className={`rounded-md px-2.5 py-1 text-xs font-semibold transition-all duration-200 sm:text-sm ${
                taxMode === "without_gst"
                  ? "bg-white text-stone-900 shadow-xs dark:bg-white/15 dark:text-white"
                  : "text-stone-600 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-100"
              }`}
            >
              Base Rate
            </button>
          </div>

          {/* Simple vs Pro Trader Mode Toggle */}
          <div
            role="group"
            aria-label="Experience mode"
            className="ml-auto inline-flex rounded-lg border border-stone-200/80 bg-stone-100/90 p-0.5 dark:border-white/[0.08] dark:bg-white/[0.04]"
          >
            <button
              type="button"
              onClick={() => onViewModeChange("simple")}
              aria-pressed={viewMode === "simple"}
              className={`rounded-md px-2.5 py-1 text-xs font-semibold transition-all duration-200 sm:text-sm ${
                viewMode === "simple"
                  ? "bg-white text-stone-900 shadow-xs dark:bg-white/15 dark:text-white"
                  : "text-stone-600 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-100"
              }`}
            >
              Simple
            </button>
            <button
              type="button"
              onClick={() => onViewModeChange("pro")}
              aria-pressed={viewMode === "pro"}
              className={`rounded-md px-2.5 py-1 text-xs font-semibold transition-all duration-200 sm:text-sm ${
                viewMode === "pro"
                  ? "bg-amber-500 text-stone-950 shadow-xs dark:bg-[#E5B84B] dark:text-stone-950"
                  : "text-stone-600 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-100"
              }`}
            >
              Pro Trader
            </button>
          </div>
        </div>
      </div>
    </header>
  );
}
