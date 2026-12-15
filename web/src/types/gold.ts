export type Purity = "24K" | "22K" | "18K";
export type WeightUnit = "10g" | "1g";
export type TaxMode = "with_gst" | "without_gst";
export type ForecastHorizon = "1d" | "7d";

export interface PriceBand {
  safe_low: number;
  likely_low: number;
  median: number;
  likely_high: number;
  safe_high: number;
}

export type RateTable = Record<TaxMode, Record<Purity, Record<WeightUnit, number>>>;
export type PriceBandTable = Record<TaxMode, Record<Purity, Record<WeightUnit, PriceBand>>>;

export interface HorizonPayload {
  label: string;
  bands_pct: PriceBand;
  cdf_101: number[];
  price_bands: PriceBandTable;
}

export interface LatestForecast {
  schema_version: string;
  generated_at_utc: string;
  ui_labels: {
    likely_band: string;
    safe_band: string;
  };
  spot_context: {
    xau_usd: number;
    xau_source: string;
    usd_inr: number;
    fx_source: string;
    overnight_global_shift_pct: number;
    gst_rate: number;
    ibja_reference_24k_10g: number | null;
    ibja_source: string | null;
    spot_divergence_warning: string | null;
  };
  rates: RateTable;
  market_mood: "Calm Market" | "Big Swings Expected" | string;
  event_alert: string | null;
  takeaway: string;
  horizons: {
    "1d": HorizonPayload;
    "7d"?: HorizonPayload;
  };
}

export interface LiveRateResponse {
  xau_usd: number;
  xau_source: string;
  usd_inr: number;
  fx_source: string;
  updated_at_utc: string;
  rates: RateTable;
}

export type SentimentLabel = "May Push Up" | "May Pull Down" | "Neutral";

export interface NewsStory {
  headline: string;
  source: string;
  url: string;
  published_at: string;
  impact_summary: string;
  sentiment_label: SentimentLabel;
}

export interface GoldNewsPayload {
  schema_version: string;
  generated_at_utc: string;
  ai_summarized: boolean;
  surprise_shock_alert: string | null;
  daily_news_takeaway: string;
  india: NewsStory[];
  global: NewsStory[];
}

export interface ScorecardPayload {
  schema_version: string;
  updated_at_utc: string;
  title: string;
  window_days: number;
  resolved_days: number;
  likely_hits: number;
  safe_hits: number;
  likely_accuracy_pct: number | null;
  safe_accuracy_pct: number | null;
  avg_error_inr_10g: number | null;
  summary_text: string;
}
