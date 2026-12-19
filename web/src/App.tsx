import { useEffect, useState } from "react";
import { AccuracyFooter } from "./components/AccuracyFooter";
import { HeroPredictionCard } from "./components/HeroPredictionCard";
import { NewsCard } from "./components/NewsCard";
import { ProTraderPanel } from "./components/ProTraderPanel";
import { SplashLoader } from "./components/SplashLoader";
import { TargetOddsCard } from "./components/TargetOddsCard";
import { TopControlBar } from "./components/TopControlBar";
import { useGoldData } from "./hooks/useGoldData";
import { useTheme } from "./hooks/useTheme";
import type { ForecastHorizon, Purity, TaxMode, ViewMode, WeightUnit } from "./types/gold";

const VIEW_MODE_KEY = "likelygold-view-mode";

function getInitialViewMode(): ViewMode {
  if (typeof window === "undefined") {
    return "simple";
  }
  try {
    const saved = window.localStorage?.getItem(VIEW_MODE_KEY);
    if (saved === "pro" || saved === "simple") {
      return saved;
    }
  } catch {
    // Ignore storage errors
  }
  return "simple";
}

export function App() {
  const [purity, setPurity] = useState<Purity>("24K");
  const [unit, setUnit] = useState<WeightUnit>("10g");
  const [taxMode, setTaxMode] = useState<TaxMode>("with_gst");
  const [horizon, setHorizon] = useState<ForecastHorizon>("1d");
  const [viewMode, setViewMode] = useState<ViewMode>(getInitialViewMode);

  const { theme, toggleTheme } = useTheme();
  const { forecast, news, scorecard, isLive, isLoading, isRefreshing, error, refresh, updateNews } =
    useGoldData();

  const [splashVisible, setSplashVisible] = useState(true);
  const [splashExiting, setSplashExiting] = useState(false);

  const handleViewModeChange = (mode: ViewMode) => {
    setViewMode(mode);
    try {
      window.localStorage?.setItem(VIEW_MODE_KEY, mode);
    } catch {
      // Ignore storage errors
    }
  };

  useEffect(() => {
    if (isLoading) {
      return;
    }
    const holdTimer = window.setTimeout(() => {
      setSplashExiting(true);
    }, 380);
    const unmountTimer = window.setTimeout(() => {
      setSplashVisible(false);
    }, 900);
    return () => {
      window.clearTimeout(holdTimer);
      window.clearTimeout(unmountTimer);
    };
  }, [isLoading]);

  if (isLoading) {
    return <SplashLoader visible={true} isExiting={false} />;
  }

  if (error || !forecast) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-3 bg-stone-50 px-4 text-center dark:bg-[#07090D]">
        <p className="text-sm font-semibold text-rose-700 dark:text-rose-400">
          {error ?? "Unable to load gold forecast data."}
        </p>
        <button
          type="button"
          onClick={() => void refresh()}
          className="rounded-lg bg-stone-900 px-4 py-2 text-xs font-semibold text-white dark:bg-[#E5B84B] dark:text-stone-950"
        >
          Try Again
        </button>
      </div>
    );
  }

  const currentRate = forecast.rates[taxMode][purity][unit];

  return (
    <div className="min-h-screen bg-stone-50 text-stone-900 transition-colors duration-300 dark:bg-[#07090D] dark:text-zinc-100">
      <SplashLoader visible={splashVisible} isExiting={splashExiting} />

      <TopControlBar
        purity={purity}
        onPurityChange={setPurity}
        unit={unit}
        onUnitChange={setUnit}
        taxMode={taxMode}
        onTaxModeChange={setTaxMode}
        viewMode={viewMode}
        onViewModeChange={handleViewModeChange}
        updatedAtUtc={forecast.generated_at_utc}
        xauUsd={forecast.spot_context.xau_usd}
        usdInr={forecast.spot_context.usd_inr}
        isLive={isLive}
        isRefreshing={isRefreshing}
        onRefresh={() => void refresh()}
        theme={theme}
        onToggleTheme={toggleTheme}
      />

      <main className="mx-auto flex max-w-6xl flex-col gap-5 px-4 py-5 sm:px-6 sm:py-7 lg:px-8">
        <HeroPredictionCard
          forecast={forecast}
          scorecard={scorecard}
          purity={purity}
          unit={unit}
          taxMode={taxMode}
          horizon={horizon}
          onHorizonChange={setHorizon}
        />

        {viewMode === "pro" && (
          <ProTraderPanel
            forecast={forecast}
            scorecard={scorecard}
            purity={purity}
            unit={unit}
            taxMode={taxMode}
          />
        )}

        {/* Desktop 2-column financial workspace; single stack on mobile/tablet */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 lg:items-start">
          <div className="lg:col-span-5">
            <TargetOddsCard
              currentRate={currentRate}
              cdf1d={forecast.horizons["1d"].cdf_101}
              cdf7d={forecast.horizons["7d"]?.cdf_101}
              purity={purity}
              unit={unit}
              horizon={horizon}
              onHorizonChange={setHorizon}
            />
          </div>

          <div className="lg:col-span-7">
            {news && <NewsCard news={news} onManualNewsRefresh={updateNews} />}
          </div>
        </div>

        {scorecard && (
          <AccuracyFooter
            scorecard={scorecard}
            pipelineUpdatedAtUtc={forecast.pipeline_generated_at_utc ?? forecast.generated_at_utc}
            newsUpdatedAtUtc={news?.generated_at_utc ?? null}
            isLive={isLive}
            liveUpdatedAtUtc={forecast.generated_at_utc}
            onManualNewsRefresh={updateNews}
          />
        )}
      </main>
    </div>
  );
}

export default App;
