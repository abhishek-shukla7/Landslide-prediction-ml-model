"""
config.py — Central configuration for Landslide Risk Prediction System.
To connect your ESP32 device, ONLY update THINGSPEAK_URL and THINGSPEAK_API_KEY below.
No other file needs to change.
"""

import os

# ── ThingSpeak IoT Integration ──────────────────────────────────────────────
# Replace YOUR_CHANNEL_ID and YOUR_API_KEY with your actual ThingSpeak values.
THINGSPEAK_CHANNEL_ID = "3322854"
THINGSPEAK_API_KEY = "5L19RMEUFBWPVJQ8"
THINGSPEAK_URL = "https://api.thingspeak.com/channels/3322854/feeds/last.json"

# ESP32 field mapping (ThingSpeak fields → sensor meanings)
# field1 → Soil Moisture  (raw ADC: 0–4095)
# field2 → Vibration      (raw value, e.g. 27020)
THINGSPEAK_FIELD_MOISTURE  = "field1"
THINGSPEAK_FIELD_VIBRATION = "field2"

# ── Normalization constants ─────────────────────────────────────────────────
MOISTURE_MAX  = 4095    # 12-bit ADC max
VIBRATION_DIV = 10000   # divisor to bring vibration into [0, ~5]

# ── Risk threshold (safety override rule) ──────────────────────────────────
MOISTURE_RISK_THRESHOLD  = 0.7   # normalised moisture above which risk escalates
VIBRATION_RISK_THRESHOLD = 3.0   # normalised vibration above which risk escalates

# ── Model paths ─────────────────────────────────────────────────────────────
MODEL_DIR          = os.path.join(os.path.dirname(__file__), "model")
IOT_MODEL_PATH     = os.path.join(MODEL_DIR, "model.pkl")
ADVANCED_MODEL_PATH = os.path.join(MODEL_DIR, "advanced_model.pkl")

# ── Dataset path ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "../data")
DATASET_PATH = os.path.join(DATA_DIR, "landslide_dataset.csv")

# ── Flask settings ───────────────────────────────────────────────────────────
FLASK_HOST  = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT  = int(os.getenv("FLASK_PORT", 5000))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

# ── HTTP request timeout (seconds) ──────────────────────────────────────────
REQUEST_TIMEOUT = 10
