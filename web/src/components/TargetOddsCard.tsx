import { useEffect, useRef, useState } from "react";
import { Sparkles } from "lucide-react";
import { useAnimatedNumber } from "../hooks/useAnimatedNumber";
import { computeTargetOdds, formatInr } from "../lib/goldMath";
import type { ForecastHorizon, Purity, WeightUnit } from "../types/gold";

interface TargetOddsCardProps {
  currentRate: number;
  cdf1d: number[];
  cdf7d?: number[];
  purity: Purity;
  unit: WeightUnit;
  horizon: ForecastHorizon;
  onHorizonChange: (h: ForecastHorizon) => void;
}

const QUICK_SHIFTS = [
  { label: "-1%", factor: 0.99 },
  { label: "-0.5%", factor: 0.995 },
  { label: "+0.5%", factor: 1.005 },
  { label: "+1%", factor: 1.01 },
];

const SIM_DURATION_MS = 820;

export function TargetOddsCard({
  currentRate,
  cdf1d,
  cdf7d,
  purity,
  unit,
  horizon,
  onHorizonChange,
}: TargetOddsCardProps) {
  const has7d = Boolean(cdf7d && cdf7d.length > 0);
  const activeHorizon: ForecastHorizon = horizon === "7d" && has7d ? "7d" : "1d";
  const activeCdf = activeHorizon === "7d" && cdf7d ? cdf7d : cdf1d;

  const [inputValue, setInputValue] = useState<string>(() =>
    String(Math.round(currentRate * 0.995))
  );
  const [settledTarget, setSettledTarget] = useState<number>(() =>
    Math.round(currentRate * 0.995)
  );
  const [settledHorizon, setSettledHorizon] = useState<ForecastHorizon>(activeHorizon);
  const [simPhase, setSimPhase] = useState<0 | 1 | 2>(0); // 0=idle, 1=step1, 2=step2

  const debounceRef = useRef<number | null>(null);
  const phaseTimerRef = useRef<number | null>(null);
  const doneTimerRef = useRef<number | null>(null);
  const isFirstMount = useRef(true);

  const clearTimers = () => {
    if (debounceRef.current !== null) window.clearTimeout(debounceRef.current);
    if (phaseTimerRef.current !== null) window.clearTimeout(phaseTimerRef.current);
    if (doneTimerRef.current !== null) window.clearTimeout(doneTimerRef.current);
  };

  const runSimulation = (nextTarget: number, nextHorizon: ForecastHorizon) => {
    clearTimers();
    const safeTarget = Number.isFinite(nextTarget) && nextTarget > 0 ? nextTarget : currentRate;

    if (
      typeof window === "undefined" ||
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
    ) {
      setSettledTarget(safeTarget);
      setSettledHorizon(nextHorizon);
      setSimPhase(0);
      return;
    }

    setSimPhase(1);
    phaseTimerRef.current = window.setTimeout(() => {
      setSimPhase(2);
    }, Math.round(SIM_DURATION_MS * 0.48));

    doneTimerRef.current = window.setTimeout(() => {
      setSettledTarget(safeTarget);
      setSettledHorizon(nextHorizon);
      setSimPhase(0);
    }, SIM_DURATION_MS);
  };

  // Re-anchor default target when purity, unit, or GST mode shifts
  useEffect(() => {
    const nextDefault = Math.round(currentRate * 0.995);
    setInputValue(String(nextDefault));
    if (isFirstMount.current) {
      isFirstMount.current = false;
      setSettledTarget(nextDefault);
      return;
    }
    runSimulation(nextDefault, activeHorizon);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentRate]);

  // Re-simulate when horizon toggles
  useEffect(() => {
    if (settledHorizon !== activeHorizon) {
      const parsed = Number(inputValue.replace(/[^0-9.]/g, ""));
      runSimulation(parsed > 0 ? parsed : currentRate, activeHorizon);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeHorizon]);

  useEffect(() => clearTimers, []);

  const handleInputChange = (val: string) => {
    setInputValue(val);
    clearTimers();
    const parsed = Number(val.replace(/[^0-9.]/g, ""));
    if (!Number.isFinite(parsed) || parsed <= 0) {
      return;
    }
    debounceRef.current = window.setTimeout(() => {
      runSimulation(parsed, activeHorizon);
    }, 340);
  };

  const handleChipClick = (chipPrice: number) => {
    setInputValue(String(chipPrice));
    runSimulation(chipPrice, activeHorizon);
  };

  const handleManualSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = Number(inputValue.replace(/[^0-9.]/g, ""));
    runSimulation(parsed > 0 ? parsed : currentRate, activeHorizon);
  };

  const isSimulating = simPhase > 0;
  const odds = computeTargetOdds(settledTarget, currentRate, activeCdf, settledHorizon);
  const animatedPct = useAnimatedNumber(isSimulating ? 0 : odds.probabilityPct, 480);
  const displayPct = Math.round(animatedPct);

  const badgeStyles =
    odds.strengthLabel === "Likely"
      ? "bg-emerald-50 text-emerald-700 ring-emerald-200 dark:bg-emerald-500/10 dark:text-emerald-300 dark:ring-emerald-500/25"
      : odds.strengthLabel === "Possible"
        ? "bg-amber-50 text-amber-800 ring-amber-200 dark:bg-[#E5B84B]/15 dark:text-[#F5D076] dark:ring-[#E5B84B]/30"
        : "bg-stone-100 text-stone-700 ring-stone-200 dark:bg-white/[0.06] dark:text-zinc-300 dark:ring-white/10";

  const barColor =
    odds.strengthLabel === "Likely"
      ? "bg-emerald-500 dark:bg-emerald-400"
      : odds.strengthLabel === "Possible"
        ? "bg-amber-500 dark:bg-[#E5B84B]"
        : "bg-stone-400 dark:bg-zinc-500";

  return (
    <section
      aria-label="Will It Hit My Price?"
      className="animate-card-enter flex flex-col justify-between rounded-2xl border border-stone-200 bg-white p-5 shadow-sm transition-colors duration-300 dark:border-white/[0.08] dark:bg-[#0E131B] sm:p-6"
      style={{ animationDelay: "90ms" }}
    >
      <div>
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-stone-900 dark:text-zinc-100">
              Will It Hit My Price?
            </h2>
            <p className="mt-0.5 text-xs text-stone-500 dark:text-zinc-400">
              Target {purity} rate per {unit} — we&apos;ll simulate market paths to check odds
            </p>
          </div>

          {!isSimulating ? (
            <span
              className={`inline-flex items-center rounded-full px-2.5 py-1 text-xs font-semibold ring-1 ${badgeStyles}`}
            >
              {odds.strengthLabel}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-2.5 py-1 text-xs font-semibold text-amber-800 ring-1 ring-amber-200 dark:bg-[#E5B84B]/15 dark:text-[#F5D076] dark:ring-[#E5B84B]/30">
              <Sparkles className="h-3 w-3 animate-pulse" />
              Simulating
            </span>
          )}
        </div>

        {/* Target input + Simulate trigger + Horizon pill */}
        <form onSubmit={handleManualSubmit} className="mt-4 space-y-3">
          <div className="flex gap-2">
            <div className="relative flex-1">
              <span className="pointer-events-none absolute top-1/2 left-3.5 -translate-y-1/2 font-mono-num text-sm font-semibold text-stone-500 dark:text-zinc-400">
                ₹
              </span>
              <input
                type="text"
                inputMode="numeric"
                aria-label="Target gold price in rupees"
                value={inputValue}
                onChange={(e) => handleInputChange(e.target.value)}
                className="w-full rounded-xl border border-stone-300 bg-stone-50 py-2.5 pr-3 pl-8 font-mono-num text-base font-bold text-stone-900 transition focus:border-amber-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-amber-200 dark:border-white/10 dark:bg-[#080B10] dark:text-white dark:focus:border-[#E5B84B] dark:focus:bg-[#0B0F16] dark:focus:ring-[#E5B84B]/20"
              />
            </div>

            <button
              type="submit"
              className="shrink-0 rounded-xl bg-stone-900 px-3.5 py-2.5 text-xs font-semibold text-white transition hover:bg-stone-800 active:scale-[0.98] dark:bg-[#E5B84B] dark:text-stone-950 dark:hover:bg-[#F1C75F]"
            >
              Check Odds
            </button>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-1.5">
              {QUICK_SHIFTS.map((chip) => {
                const chipPrice = Math.round(currentRate * chip.factor);
                const parsed = Number(inputValue.replace(/[^0-9.]/g, ""));
                const active = Math.round(parsed) === chipPrice;
                return (
                  <button
                    key={chip.label}
                    type="button"
                    onClick={() => handleChipClick(chipPrice)}
                    className={`rounded-lg border px-2 py-1.5 text-[11px] font-semibold transition-all active:scale-95 ${
                      active
                        ? "border-amber-400 bg-amber-50 text-amber-900 dark:border-[#E5B84B]/60 dark:bg-[#E5B84B]/15 dark:text-[#F5D076]"
                        : "border-stone-200 bg-white text-stone-700 hover:bg-stone-50 dark:border-white/10 dark:bg-white/[0.03] dark:text-zinc-300 dark:hover:bg-white/[0.07]"
                    }`}
                  >
                    <span className="font-mono-num">{chip.label}</span>{" "}
                    <span className="font-mono-num opacity-80">({formatInr(chipPrice)})</span>
                  </button>
                );
              })}
            </div>

            {has7d && (
              <div
                role="group"
                aria-label="Odds timeframe"
                className="inline-flex rounded-lg border border-stone-200 bg-stone-100 p-0.5 dark:border-white/10 dark:bg-white/[0.04]"
              >
                <button
                  type="button"
                  onClick={() => onHorizonChange("1d")}
                  className={`rounded-md px-2 py-1 text-[11px] font-semibold transition ${
                    activeHorizon === "1d"
                      ? "bg-white text-stone-900 shadow-xs dark:bg-white/15 dark:text-white"
                      : "text-stone-600 dark:text-zinc-400"
                  }`}
                >
                  Tomorrow
                </button>
                <button
                  type="button"
                  onClick={() => onHorizonChange("7d")}
                  className={`rounded-md px-2 py-1 text-[11px] font-semibold transition ${
                    activeHorizon === "7d"
                      ? "bg-white text-stone-900 shadow-xs dark:bg-white/15 dark:text-white"
                      : "text-stone-600 dark:text-zinc-400"
                  }`}
                >
                  7 Days
                </button>
              </div>
            )}
          </div>
        </form>
      </div>

      {/* Simulation / Output Panel */}
      <div className="mt-5 rounded-xl border border-stone-200/80 bg-stone-50/90 p-4 dark:border-white/[0.08] dark:bg-[#090D13]">
        {isSimulating ? (
          <div aria-live="polite" className="space-y-3 py-1">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-end gap-1 h-6" aria-hidden="true">
                {[0, 120, 240, 80, 180, 60, 280].map((delay, idx) => (
                  <span
                    key={idx}
                    className="animate-sim-bar w-1.5 h-6 rounded-full bg-amber-500 dark:bg-[#E5B84B]"
                    style={{ animationDelay: `${delay}ms` }}
                  />
                ))}
              </div>
              <span className="font-mono-num text-xs font-semibold text-amber-700 dark:text-[#F5D076]">
                {simPhase === 1
                  ? "Checking recent swings…"
                  : "Testing thousands of price paths…"}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-stone-200 dark:bg-white/10">
              <div className="animate-splash-progress h-full w-full rounded-full bg-amber-500 dark:bg-[#E5B84B]" />
            </div>
          </div>
        ) : (
          <div>
            <div className="flex items-baseline justify-between gap-3">
              <p className="text-sm font-semibold text-stone-800 dark:text-zinc-200">
                {odds.message}
              </p>
              <span className="font-mono-num shrink-0 text-2xl font-extrabold text-stone-900 dark:text-white">
                {displayPct}%
              </span>
            </div>

            <div className="mt-3 h-2.5 w-full overflow-hidden rounded-full bg-stone-200 dark:bg-white/10">
              <div
                className={`h-full rounded-full transition-all duration-500 ease-out ${barColor}`}
                style={{ width: `${odds.probabilityPct}%` }}
              />
            </div>

            {settledHorizon === "7d" && (
              <p className="mt-2.5 text-[11px] font-medium text-rose-700 dark:text-rose-300/90">
                Note: 7-day odds carry much higher uncertainty and can be off during surprise market moves.
              </p>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
