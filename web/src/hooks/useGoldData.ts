import { useCallback, useEffect, useState } from "react";
import { mergeLiveRateIntoForecast } from "../lib/goldMath";
import type {
  GoldNewsPayload,
  LatestForecast,
  LiveRateResponse,
  ScorecardPayload,
} from "../types/gold";

const REFRESH_INTERVAL_MS = 180_000; // 3 minutes

export interface UseGoldDataResult {
  forecast: LatestForecast | null;
  news: GoldNewsPayload | null;
  scorecard: ScorecardPayload | null;
  isLive: boolean;
  isLoading: boolean;
  isRefreshing: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

async function fetchStaticJson<T>(path: string): Promise<T> {
  const resp = await fetch(path, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`Failed to load ${path} (${resp.status})`);
  }
  return (await resp.json()) as T;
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

      let finalForecast = latestData;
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

      setForecast(finalForecast);
      setNews(newsData);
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

  return {
    forecast,
    news,
    scorecard,
    isLive,
    isLoading,
    isRefreshing,
    error,
    refresh,
  };
}
