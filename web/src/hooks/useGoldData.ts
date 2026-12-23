import { useCallback, useEffect, useState } from "react";
import { applySessionMultiplierToForecast, mergeLiveRateIntoForecast } from "../lib/goldMath";
import type {
  GoldNewsPayload,
  LatestForecast,
  LiveRateResponse,
  ScorecardPayload,
} from "../types/gold";

const REFRESH_INTERVAL_MS = 180_000; // 3 minutes
const STALE_NEWS_HOURS = 5;

export interface UseGoldDataResult {
  forecast: LatestForecast | null;
  news: GoldNewsPayload | null;
  scorecard: ScorecardPayload | null;
  isLive: boolean;
  isLoading: boolean;
  isRefreshing: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  updateNews: (nextNews: GoldNewsPayload) => void;
}

async function fetchStaticJson<T>(path: string): Promise<T> {
  const resp = await fetch(path, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`Failed to load ${path} (${resp.status})`);
  }
  return (await resp.json()) as T;
}

function isNewsOlderThanHours(news: GoldNewsPayload, maxHours: number): boolean {
  const ts = new Date(news.generated_at_utc).getTime();
  if (Number.isNaN(ts)) {
    return true;
  }
  return Date.now() - ts > maxHours * 3_600_000;
}

export function useGoldData(): UseGoldDataResult {
  const [forecast, setForecast] = useState<LatestForecast | null>(null);
  const [news, setNews] = useState<GoldNewsPayload | null>(null);
  const [scorecard, setScorecard] = useState<ScorecardPayload | null>(null);
  const [isLive, setIsLive] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async (isInitial = false) => {
    if (!isInitial) {
      setIsRefreshing(true);
    }
    try {
      const [latestData, newsData, scorecardData] = await Promise.all([
        fetchStaticJson<LatestForecast>("/data/latest.json"),
        fetchStaticJson<GoldNewsPayload>("/data/news.json"),
        fetchStaticJson<ScorecardPayload>("/data/scorecard.json"),
      ]);

      let finalForecast = applySessionMultiplierToForecast(latestData);
      let liveSucceeded = false;

      // Attempt active edge live rate; silently fall back to snapshot if unavailable
      try {
        const liveResp = await fetch("/api/live-rate", { cache: "no-store" });
        if (liveResp.ok) {
          const contentType = liveResp.headers.get("content-type") ?? "";
          if (contentType.includes("application/json")) {
            const liveJson = (await liveResp.json()) as LiveRateResponse;
            if (liveJson?.rates?.with_gst?.["24K"]?.["10g"]) {
              finalForecast = mergeLiveRateIntoForecast(latestData, liveJson);
              liveSucceeded = true;
            }
          }
        }
      } catch {
        // Silent fallback to latest.json snapshot
      }

      // If static news.json is > 5 hours old, fetch fresh edge RSS + auto-trigger GH workflow
      let finalNews = newsData;
      if (isNewsOlderThanHours(newsData, STALE_NEWS_HOURS)) {
        try {
          const liveNewsResp = await fetch("/api/live-news?trigger=1", { cache: "no-store" });
          if (liveNewsResp.ok) {
            const contentType = liveNewsResp.headers.get("content-type") ?? "";
            if (contentType.includes("application/json")) {
              const liveNewsJson = (await liveNewsResp.json()) as GoldNewsPayload;
              if (
                Array.isArray(liveNewsJson?.india) &&
                Array.isArray(liveNewsJson?.global) &&
                (liveNewsJson.india.length > 0 || liveNewsJson.global.length > 0)
              ) {
                finalNews = liveNewsJson;
              }
            }
          }
        } catch {
          // Silent fallback to static news.json
        }
      }

      setForecast(finalForecast);
      setNews(finalNews);
      setScorecard(scorecardData);
      setIsLive(liveSucceeded);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load gold rates");
    } finally {
      setIsLoading(false);
      setIsRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadAll(true);
    const timer = window.setInterval(() => {
      void loadAll(false);
    }, REFRESH_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [loadAll]);

  const refresh = useCallback(async () => {
    await loadAll(false);
  }, [loadAll]);

  const updateNews = useCallback((nextNews: GoldNewsPayload) => {
    setNews(nextNews);
  }, []);

  return {
    forecast,
    news,
    scorecard,
    isLive,
    isLoading,
    isRefreshing,
    error,
    refresh,
    updateNews,
  };
}
