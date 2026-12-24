export type Purity = "24K" | "22K" | "18K";
export type WeightUnit = "10g" | "1g";
export type TaxMode = "with_gst" | "without_gst";
export type ForecastHorizon = "1d" | "7d";
export type ViewMode = "simple" | "pro";
export type SignalDirection = "Bullish" | "Neutral" | "Bearish";

export interface PriceBand {
  safe_low: number;
  likely_low: number;
  core_low?: number;
  median: number;
  core_high?: number;
  likely_high: number;
  safe_high: number;
}

export type RateTable = Record<TaxMode, Record<Purity, Record<WeightUnit, number>>>;
export type PriceBandTable = Record<TaxMode, Record<Purity, Record<WeightUnit, PriceBand>>>;

export interface DailyHorizonStep {
  day: number;
  date: string;
  bands_pct: PriceBand;
  price_bands: PriceBandTable;
}

export interface HorizonPayload {
  label: string;
  bands_pct: PriceBand;
  cdf_101: number[];
  price_bands: PriceBandTable;
  daily_path?: DailyHorizonStep[];
  remaining_vol_multiplier_by_utc_hour?: number[];
  weekend_multiplier?: number;
  next_fix_target_by_utc_hour?: string[];
  active_session_preview?: {
    utc_hour: number;
    multiplier: number;
    is_weekend: boolean;
    next_fix?: string;
    core_width_24k_10g_gst?: number;
    likely_width_24k_10g_gst: number;
    safe_width_24k_10g_gst: number;
  };
}

export interface TechnicalSnapshot {
  summary: {
    overall_signal: string;
    oscillator_signal: string;
    moving_average_signal: string;
    osc_counts: { bullish: number; neutral: number; bearish: number };
    ma_counts: { bullish: number; neutral: number; bearish: number };
  };
  pivots_pct_from_spot: {
    s3: number;
    s2: number;
    s1: number;
    pivot: number;
    r1: number;
    r2: number;
    r3: number;
  };
  range_pct_from_spot: {
    high_20d: number;
    low_20d: number;
    high_52w: number;
    low_52w: number;
  };
  oscillators: Array<{
    name: string;
    value: string;
    note: string;
    signal: SignalDirection;
  }>;
  moving_averages: Array<{
    period: string;
    sma_pct_from_spot: number;
    ema_pct_from_spot: number;
    signal: SignalDirection;
  }>;
  macro_pulse: {
    dxy: number | null;
    real_yield_10y_pct: number | null;
    vix: number | null;
    gold_silver_ratio: number | null;
    nifty_5d_pct: number | null;
    etf_spread_5d_pct: number | null;
  };
}

export interface IntradaySparklinePoint {
  ts_utc: string;
  rate_24k_10g_base: number;
}

export interface WeekendPulse {
  change_pct_24h: number;
  status: "quiet" | "surge" | "drop";
}

export interface LatestForecast {
  schema_version: string;
  generated_at_utc: string;
  pipeline_generated_at_utc?: string;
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
    kalman_basis_inr?: number;
    kalman_basis_n_obs?: number;
  };
  rates: RateTable;
  intraday_sparkline?: IntradaySparklinePoint[];
  weekend_pulse?: WeekendPulse | null;
  market_mood: "Calm Market" | "Big Swings Expected" | string;
  event_alert: string | null;
  takeaway: string;
  horizons: {
    "1d": HorizonPayload;
    "7d"?: HorizonPayload;
  };
  technicals?: TechnicalSnapshot;
}

export interface LiveRateResponse {
  xau_usd: number;
  xau_source: string;
  usd_inr: number;
  fx_source: string;
  updated_at_utc: string;
  weekend_closure?: boolean;
  weekend_pulse?: WeekendPulse | null;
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

export interface ScorecardEntry {
  date: string;
  predicted_median_24k_10g: number;
  actual_24k_10g: number;
  hit_likely: boolean;
  hit_safe: boolean;
  error_inr_10g: number;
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
  recent_entries?: ScorecardEntry[];
}
