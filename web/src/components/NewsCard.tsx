import { useState, type FormEvent } from "react";
import { AlertCircle, Clock, ExternalLink, Lock, RefreshCw, Sparkles } from "lucide-react";
import { formatRelativeTime, getNewsFreshnessStatus } from "../lib/goldMath";
import type { GoldNewsPayload, SentimentLabel } from "../types/gold";

interface NewsCardProps {
  news: GoldNewsPayload;
  onManualNewsRefresh?: (nextNews: GoldNewsPayload) => void;
}

const SENTIMENT_STYLES: Record<SentimentLabel, string> = {
  "May Push Up":
    "bg-emerald-50 text-emerald-700 ring-emerald-200 dark:bg-emerald-500/10 dark:text-emerald-300 dark:ring-emerald-500/25",
  "May Pull Down":
    "bg-rose-50 text-rose-700 ring-rose-200 dark:bg-rose-500/10 dark:text-rose-300 dark:ring-rose-500/25",
  Neutral:
    "bg-slate-100 text-slate-700 ring-slate-200 dark:bg-white/[0.06] dark:text-zinc-300 dark:ring-white/10",
};

const SENTIMENT_BORDER: Record<SentimentLabel, string> = {
  "May Push Up": "border-l-emerald-500 dark:border-l-emerald-400",
  "May Pull Down": "border-l-rose-500 dark:border-l-rose-400",
  Neutral: "border-l-stone-300 dark:border-l-zinc-600",
};

export function NewsCard({ news, onManualNewsRefresh }: NewsCardProps) {
  const [activeTab, setActiveTab] = useState<"india" | "global">("india");
  const [refreshOpen, setRefreshOpen] = useState(false);
  const [password, setPassword] = useState("");
  const [refreshBusy, setRefreshBusy] = useState(false);
  const [refreshMsg, setRefreshMsg] = useState<{ ok: boolean; text: string } | null>(null);

  const stories = activeTab === "india" ? news.india : news.global;
  const freshness = getNewsFreshnessStatus(news.generated_at_utc);

  const handleNewsRefresh = async (e: FormEvent) => {
    e.preventDefault();
    if (!password.trim() || refreshBusy) {
      return;
    }
    setRefreshBusy(true);
    setRefreshMsg(null);
    try {
      const resp = await fetch("/api/trigger-automation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password, target: "news" }),
      });
      const data = (await resp.json()) as {
        ok?: boolean;
        message?: string;
        error?: string;
        news?: GoldNewsPayload;
      };
      if (!resp.ok || !data?.ok) {
        setRefreshMsg({
          ok: false,
          text: data?.error || `Refresh failed (${resp.status})`,
        });
        return;
      }
      if (data.news && onManualNewsRefresh) {
        onManualNewsRefresh(data.news);
      }
      setPassword("");
      setRefreshMsg({
        ok: true,
        text: data.message || "News refreshed successfully.",
      });
    } catch {
      setRefreshMsg({
        ok: false,
        text: "Unable to reach live edge endpoint right now.",
      });
    } finally {
      setRefreshBusy(false);
    }
  };

  const freshnessBadgeStyle =
    freshness.level === "fresh"
      ? "bg-emerald-50 text-emerald-700 ring-emerald-200 dark:bg-emerald-500/10 dark:text-emerald-300 dark:ring-emerald-500/25"
      : freshness.level === "aging"
        ? "bg-amber-50 text-amber-800 ring-amber-200 dark:bg-amber-500/10 dark:text-amber-300 dark:ring-amber-500/25"
        : "bg-rose-50 text-rose-700 ring-rose-200 dark:bg-rose-500/10 dark:text-rose-300 dark:ring-rose-500/25";

  const freshnessDot =
    freshness.level === "fresh"
      ? "bg-emerald-500"
      : freshness.level === "aging"
        ? "bg-amber-500"
        : "bg-rose-500";

  return (
    <section
      aria-label="Today's Gold News"
      className="animate-card-enter rounded-2xl border border-stone-200 bg-white p-5 shadow-sm transition-colors duration-300 dark:border-white/[0.08] dark:bg-[#0E131B] sm:p-6"
      style={{ animationDelay: "160ms" }}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-base font-bold text-stone-900 dark:text-zinc-100">
              Today&apos;s Gold News
            </h2>
            <span
              title={`Last fetched: ${freshness.istText}`}
              className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[10px] font-semibold ring-1 ${freshnessBadgeStyle}`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${freshnessDot}`} />
              <span>
                {freshness.label} · {freshness.ageText}
              </span>
            </span>
          </div>
          <p className="mt-0.5 flex flex-wrap items-center gap-1.5 text-xs text-stone-500 dark:text-zinc-400">
            <Clock className="h-3 w-3" />
            <span>Checked {freshness.istText}</span>
            <span>·</span>
            <span className="inline-flex items-center gap-1">
              {news.ai_summarized && <Sparkles className="h-3 w-3 text-amber-500 dark:text-[#E5B84B]" />}
              {news.ai_summarized ? "AI Summary" : "Raw Headlines"}
            </span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setRefreshOpen((prev) => !prev)}
            aria-expanded={refreshOpen}
            aria-label="Password-protected news refresh"
            title="Refresh gold news"
            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
              refreshOpen
                ? "border-amber-400 bg-amber-50 text-amber-800 dark:border-[#E5B84B]/50 dark:bg-[#E5B84B]/15 dark:text-[#F5D076]"
                : "border-stone-200/80 bg-stone-50 text-stone-600 hover:border-stone-300 hover:text-stone-900 dark:border-white/[0.08] dark:bg-white/[0.04] dark:text-zinc-300 dark:hover:text-white"
            }`}
          >
            <Lock className="h-3 w-3" />
            <span>Refresh</span>
          </button>

          <div
            role="tablist"
            aria-label="News region"
            className="inline-flex rounded-lg border border-stone-200/80 bg-stone-100 p-0.5 dark:border-white/[0.08] dark:bg-white/[0.04]"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "india"}
              onClick={() => setActiveTab("india")}
              className={`rounded-md px-3.5 py-1.5 text-xs font-semibold transition-all duration-200 ${
                activeTab === "india"
                  ? "bg-white text-stone-900 shadow-xs dark:bg-[#E5B84B] dark:text-stone-950"
                  : "text-stone-600 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-100"
              }`}
            >
              India
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "global"}
              onClick={() => setActiveTab("global")}
              className={`rounded-md px-3.5 py-1.5 text-xs font-semibold transition-all duration-200 ${
                activeTab === "global"
                  ? "bg-white text-stone-900 shadow-xs dark:bg-[#E5B84B] dark:text-stone-950"
                  : "text-stone-600 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-100"
              }`}
            >
              Global
            </button>
          </div>
        </div>
      </div>

      {refreshOpen && (
        <div className="mt-3 rounded-xl border border-stone-200/80 bg-stone-50/90 p-3 dark:border-white/[0.08] dark:bg-[#090D13]">
          <form
            onSubmit={(e) => void handleNewsRefresh(e)}
            className="flex flex-col gap-2 sm:flex-row sm:items-center"
          >
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              aria-label="News refresh password"
              placeholder="Enter admin password to refresh news"
              className="w-full flex-1 rounded-lg border border-stone-300 bg-white px-3 py-1.5 text-xs text-stone-900 placeholder:text-stone-400 focus:border-amber-500 focus:outline-none dark:border-white/10 dark:bg-[#07090D] dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:border-[#E5B84B]"
            />
            <button
              type="submit"
              disabled={refreshBusy || !password.trim()}
              className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg bg-stone-900 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-stone-800 disabled:opacity-50 dark:bg-[#E5B84B] dark:text-stone-950 dark:hover:bg-[#F1C75F]"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${refreshBusy ? "animate-spin" : ""}`} />
              <span>{refreshBusy ? "Refreshing…" : "Refresh News"}</span>
            </button>
          </form>
          {refreshMsg && (
            <p
              className={`mt-2 text-[11px] font-medium ${
                refreshMsg.ok
                  ? "text-emerald-700 dark:text-emerald-300"
                  : "text-rose-700 dark:text-rose-300"
              }`}
            >
              {refreshMsg.text}
            </p>
          )}
        </div>
      )}

      {news.surprise_shock_alert && (
        <div className="mt-4 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-sm font-medium text-rose-900 dark:border-rose-500/35 dark:bg-rose-500/10 dark:text-rose-200">
          <AlertCircle className="h-4 w-4 shrink-0 text-rose-600 dark:text-rose-400" />
          <span>{news.surprise_shock_alert}</span>
        </div>
      )}

      <p className="mt-3.5 rounded-xl border border-stone-200/70 bg-stone-50 px-3.5 py-2.5 text-xs leading-relaxed text-stone-700 dark:border-white/[0.06] dark:bg-[#090D13] dark:text-zinc-300 sm:text-sm">
        {news.daily_news_takeaway}
      </p>

      <div key={activeTab} className="mt-4 space-y-2.5">
        {stories.slice(0, 4).map((story) => (
          <article
            key={story.url || story.headline}
            className={`rounded-xl border border-stone-200/70 border-l-2 bg-stone-50/50 p-3.5 transition-colors hover:bg-stone-50 dark:border-white/[0.06] dark:bg-white/[0.02] dark:hover:bg-white/[0.04] ${
              SENTIMENT_BORDER[story.sentiment_label]
            }`}
          >
            <div className="flex flex-wrap items-start justify-between gap-2">
              <a
                href={story.url}
                target="_blank"
                rel="noopener noreferrer"
                className="group inline-flex flex-1 items-start gap-1.5 text-sm font-semibold text-stone-900 transition-colors hover:text-amber-700 dark:text-zinc-100 dark:hover:text-[#F5D076]"
              >
                <span>{story.headline}</span>
                <ExternalLink className="mt-0.5 h-3.5 w-3.5 shrink-0 text-stone-400 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-amber-600 dark:text-zinc-500 dark:group-hover:text-[#F5D076]" />
              </a>

              <span
                className={`inline-flex shrink-0 items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ${
                  SENTIMENT_STYLES[story.sentiment_label]
                }`}
              >
                {story.sentiment_label}
              </span>
            </div>

            <p className="mt-1.5 text-xs leading-relaxed text-stone-600 dark:text-zinc-400">
              {story.impact_summary}
            </p>
            <p className="mt-1.5 font-mono-num text-[11px] font-medium text-stone-400 dark:text-zinc-500">
              {story.source} · {formatRelativeTime(story.published_at)}
            </p>
          </article>
        ))}
      </div>
    </section>
  );
}
