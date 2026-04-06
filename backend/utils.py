"""
utils.py — Sensor data fetching, normalisation, and prediction utilities.

All ThingSpeak credentials are read from config.py.
To point at a different device, only edit config.py.
"""

import logging
import pickle
from typing import Any, Dict

import numpy as np
import requests

from config import (
    THINGSPEAK_URL,
    THINGSPEAK_API_KEY,
    THINGSPEAK_FIELD_MOISTURE,
    THINGSPEAK_FIELD_VIBRATION,
    MOISTURE_MAX,
    VIBRATION_DIV,
    MOISTURE_RISK_THRESHOLD,
    VIBRATION_RISK_THRESHOLD,
    IOT_MODEL_PATH,
    ADVANCED_MODEL_PATH,
    REQUEST_TIMEOUT,
)

# ── Logging ──────────────────────────────────────────────────────────────────
log = logging.getLogger(__name__)

# ── Model cache (loaded once, reused) ────────────────────────────────────────
_iot_model      = None
_advanced_model = None


def _load_model(path: str):
    """Load a pickled sklearn Pipeline from disk."""
    with open(path, "rb") as f:
        model = pickle.load(f)
    log.info("Model loaded from %s", path)
    return model


def get_iot_model():
    """Return the cached IoT model, loading it on first call."""
    global _iot_model
    if _iot_model is None:
        _iot_model = _load_model(IOT_MODEL_PATH)
    return _iot_model


def get_advanced_model():
    """Return the cached Advanced model, loading it on first call."""
    global _advanced_model
    if _advanced_model is None:
        _advanced_model = _load_model(ADVANCED_MODEL_PATH)
    return _advanced_model


# ── Normalisation ─────────────────────────────────────────────────────────────

def normalize_moisture(raw: float) -> float:
    """
    Convert raw ADC soil-moisture reading (0–4095) to [0, 1].
    Values outside the ADC range are clamped.
    """
    normalised = float(raw) / MOISTURE_MAX
    return float(np.clip(normalised, 0.0, 1.0))


def normalize_vibration(raw: float) -> float:
    """
    Convert raw vibration sensor value to a normalised scale [0, ~5].
    Typical ESP32 output ~27000 → ~2.7.
    """
    normalised = float(raw) / VIBRATION_DIV
    return max(0.0, normalised)


# ── ThingSpeak fetch ──────────────────────────────────────────────────────────

def fetch_sensor_data() -> Dict[str, Any]:
    """
    Fetch the latest sensor reading from ThingSpeak.

    Returns:
        {
            "moisture":  float,   # normalised [0, 1]
            "vibration": float,   # normalised [0, ~5]
            "buzzer":    bool     # always False (driven by ESP32 firmware)
        }

    Raises:
        RuntimeError if the ThingSpeak API is unreachable or returns bad data.
    """
    params = {"api_key": THINGSPEAK_API_KEY}
    log.info("Fetching sensor data from ThingSpeak: %s", THINGSPEAK_URL)

    try:
        response = requests.get(THINGSPEAK_URL, params=params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        raise RuntimeError(
            f"ThingSpeak request timed out after {REQUEST_TIMEOUT}s. "
            "Check your internet connection or ThingSpeak channel ID."
        )
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(f"Cannot reach ThingSpeak: {exc}")
    except requests.exceptions.HTTPError as exc:
        raise RuntimeError(f"ThingSpeak returned an error: {exc}")
    
    

    data = response.json()
    raw_moisture  = data.get(THINGSPEAK_FIELD_MOISTURE)
    raw_vibration = data.get(THINGSPEAK_FIELD_VIBRATION)

    if raw_moisture is None or raw_vibration is None:
        raise RuntimeError(
        f"Missing fields in ThingSpeak response. "
        f"Expected '{THINGSPEAK_FIELD_MOISTURE}' and '{THINGSPEAK_FIELD_VIBRATION}'. "
        f"Got: {list(data.keys())}"
    )
   
    try:
        moisture  = normalize_moisture(float(raw_moisture))
        vibration = normalize_vibration(float(raw_vibration))
    except ValueError as exc:
        raise RuntimeError(f"Non-numeric sensor value received: {exc}")

    log.info(
        "Raw sensor values — moisture: %s, vibration: %s",
        raw_moisture, raw_vibration
    )
    log.info(
        "Normalised values — moisture: %.4f, vibration: %.4f",
        moisture, vibration
    )

    return {
        "moisture":  moisture,
        "vibration": vibration,
        "buzzer":    False,
    }


# ── Prediction ────────────────────────────────────────────────────────────────

def predict_iot(moisture: float, vibration: float) -> Dict[str, Any]:
    """
    Predict landslide risk from IoT sensor readings.

    Safety override: if moisture > threshold AND vibration > threshold,
    the result is forced to HIGH RISK regardless of model output.

    Args:
        moisture  — normalised moisture value [0, 1]
        vibration — normalised vibration value [0, ~5]

    Returns:
        {
            "prediction":  "HIGH RISK" | "SAFE",
            "probability": float        # [0, 1]
        }
    """
    model = get_iot_model()
    X = np.array([[moisture, vibration]], dtype=float)

    model_label = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])   # P(HIGH RISK)

    # Safety override — physical threshold check
    safety_triggered = (
        moisture  > MOISTURE_RISK_THRESHOLD and
        vibration > VIBRATION_RISK_THRESHOLD
    )

    if safety_triggered:
        log.warning(
            "Safety threshold triggered — moisture=%.4f, vibration=%.4f",
            moisture, vibration
        )
        prediction = "HIGH RISK"
        probability = max(probability, 0.90)   # floor probability at 90%
    else:
        prediction = "HIGH RISK" if model_label == 1 else "SAFE"

    log.info(
        "IoT prediction — %s (prob=%.4f, safety_override=%s)",
        prediction, probability, safety_triggered
    )

    return {
        "prediction":       prediction,
        "probability":      round(probability, 4),
        "safety_triggered": safety_triggered,
    }


def predict_advanced(
    rainfall_mm: float,
    slope_angle: float,
    soil_saturation: float,
    vegetation_cover: float,
    earthquake_activity: float,
    proximity_to_water: float,
    soil_type_gravel: int,
    soil_type_sand: int,
    soil_type_silt: int,
) -> Dict[str, Any]:
    """
    Predict landslide risk using the full 9-feature advanced model.

    Feature order must match training order:
        Rainfall_mm, Slope_Angle, Soil_Saturation, Vegetation_Cover,
        Earthquake_Activity, Proximity_to_Water,
        Soil_Type_Gravel, Soil_Type_Sand, Soil_Type_Silt

    Returns:
        {
            "prediction":  "HIGH RISK" | "SAFE",
            "probability": float
        }
    """
    model = get_advanced_model()
    X = np.array([[
        rainfall_mm,
        slope_angle,
        soil_saturation,
        vegetation_cover,
        earthquake_activity,
        proximity_to_water,
        soil_type_gravel,
        soil_type_sand,
        soil_type_silt,
    ]], dtype=float)

    model_label = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])
    prediction  = "HIGH RISK" if model_label == 1 else "SAFE"

    log.info("Advanced prediction — %s (prob=%.4f)", prediction, probability)

    return {
        "prediction":  prediction,
        "probability": round(probability, 4),
    }
