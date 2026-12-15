"""Centralized physical, tax, and purity constants for Indian gold pricing."""

# Conversion and purity constants
TROY_OUNCE_IN_GRAMS: float = 31.1035
GRAMS_PER_UNIT: dict[str, float] = {
    "10g": 10.0,
    "1g": 1.0,
}

PURITY_FACTORS: dict[str, float] = {
    "24K": 1.000,
    "22K": 0.916,
    "18K": 0.750,
}

# Indian customs duty & GST
IMPORT_DUTY_RATE: float = 0.15
GST_RATE: float = 0.03

# Default local jeweller/bullion spread (INR per 10g 24K before GST)
DEFAULT_LOCAL_SPREAD_INR_PER_10G: float = 0.0

# Data sanity thresholds
SPOT_DIVERGENCE_THRESHOLD: float = 0.02  # >2% cross-source divergence warning
SPIKE_ZSCORE_THRESHOLD: float = 5.0      # >5-sigma single-tick spike filter

# API request defaults
DEFAULT_HTTP_TIMEOUT_SEC: float = 10.0
