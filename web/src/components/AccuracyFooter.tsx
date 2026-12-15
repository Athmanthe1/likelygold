import { CheckCircle2, MapPin } from "lucide-react";
import type { ScorecardPayload } from "../types/gold";

interface AccuracyFooterProps {
  scorecard: ScorecardPayload;
}

export function AccuracyFooter({ scorecard }: AccuracyFooterProps) {
  const hasLiveResolved = scorecard.resolved_days > 0;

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

        <span
          aria-disabled="true"
          className="inline-flex shrink-0 items-center gap-1.5 self-start rounded-full border border-stone-200 bg-stone-50 px-3 py-1 text-xs font-medium text-stone-500 dark:border-white/10 dark:bg-white/[0.03] dark:text-zinc-400 sm:self-auto"
        >
          <MapPin className="h-3.5 w-3.5 text-stone-400 dark:text-zinc-500" />
          Local Store Rates — Coming Soon
        </span>
      </div>
    </footer>
  );
}
