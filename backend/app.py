"""
app.py — Flask REST API for Landslide Risk Prediction System.

Routes:
    GET  /                  → API info
    GET  /health            → health check
    GET  /predict           → live IoT prediction (ThingSpeak)
    POST /predict           → manual IoT prediction (JSON body)
    POST /predict-advanced  → full-feature advanced prediction (JSON body)

Start the server:
    python app.py
"""

import logging
import os
from datetime import datetime, timezone

from flask import Flask, jsonify, request
from flask_cors import CORS

from config import FLASK_HOST, FLASK_PORT, FLASK_DEBUG
from utils import fetch_sensor_data, predict_iot, predict_advanced

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _error(message: str, status: int = 400):
    log.error("Error %d: %s", status, message)
    return jsonify({"error": message, "timestamp": _timestamp()}), status


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Return API metadata."""
    return jsonify({
        "name":        "Landslide Risk Prediction API",
        "version":     "1.0.0",
        "description": "Real-time IoT-based landslide risk prediction using ESP32 + ThingSpeak",
        "endpoints": {
            "GET  /":                  "API info (this response)",
            "GET  /health":            "Health check",
            "GET  /predict":           "Live prediction from ThingSpeak (IoT mode)",
            "POST /predict":           "Manual IoT prediction — body: {moisture, vibration}",
            "POST /predict-advanced":  (
                "Advanced prediction — body: {rainfall_mm, slope_angle, "
                "soil_saturation, vegetation_cover, earthquake_activity, "
                "proximity_to_water, soil_type_gravel, soil_type_sand, soil_type_silt}"
            ),
        },
        "timestamp": _timestamp(),
    })


@app.route("/health", methods=["GET"])
def health():
    """Health check — confirms server is running and models are loadable."""
    model_status = {}
    for label, path_key in [("iot_model", "model/model.pkl"),
                             ("advanced_model", "model/advanced_model.pkl")]:
        full_path = os.path.join(os.path.dirname(__file__), path_key)
        model_status[label] = "ok" if os.path.exists(full_path) else "missing"

    overall = "healthy" if all(v == "ok" for v in model_status.values()) else "degraded"
    status_code = 200 if overall == "healthy" else 503

    return jsonify({
        "status":    overall,
        "models":    model_status,
        "timestamp": _timestamp(),
    }), status_code


@app.route("/predict", methods=["GET"])
def predict_live():
    """
    GET /predict
    Fetch the latest readings from ThingSpeak and return a risk prediction.
    """
    try:
        sensor = fetch_sensor_data()
    except RuntimeError as exc:
        return _error(f"Failed to fetch sensor data: {exc}", 502)
    except Exception as exc:
        return _error(f"Unexpected error fetching sensor data: {exc}", 500)

    try:
        result = predict_iot(sensor["moisture"], sensor["vibration"])
    except Exception as exc:
        return _error(f"Prediction error: {exc}", 500)

    return jsonify({
        "source":           "thingspeak_live",
        "moisture":         round(sensor["moisture"], 4),
        "vibration":        round(sensor["vibration"], 4),
        "prediction":       result["prediction"],
        "probability":      result["probability"],
        "safety_triggered": result.get("safety_triggered", False),
        "timestamp":        _timestamp(),
    })


@app.route("/predict", methods=["POST"])
def predict_manual():
    """
    POST /predict
    Accept manually supplied sensor values for IoT prediction.

    Body (JSON):
        {
            "moisture":  float,   # normalised [0, 1]
            "vibration": float    # normalised [0, ~5]
        }

    Or supply raw ADC values and the API will normalise:
        {
            "raw_moisture":  int,    # 0–4095
            "raw_vibration": float   # e.g. 27020
        }
    """
    body = request.get_json(silent=True)
    if not body:
        return _error("Request body must be valid JSON.")

    # Support both pre-normalised and raw inputs
    if "raw_moisture" in body or "raw_vibration" in body:
        from utils import normalize_moisture, normalize_vibration
        try:
            moisture  = normalize_moisture(float(body["raw_moisture"]))
            vibration = normalize_vibration(float(body["raw_vibration"]))
        except (KeyError, TypeError, ValueError) as exc:
            return _error(f"Invalid raw sensor value: {exc}")
    else:
        try:
            moisture  = float(body["moisture"])
            vibration = float(body["vibration"])
        except (KeyError, TypeError, ValueError):
            return _error("Body must contain 'moisture' and 'vibration' (or 'raw_moisture' and 'raw_vibration').")

    # Basic range validation
    if not 0.0 <= moisture <= 1.0:
        return _error(f"'moisture' must be in [0, 1], got {moisture}.")
    if vibration < 0.0:
        return _error(f"'vibration' must be >= 0, got {vibration}.")

    try:
        result = predict_iot(moisture, vibration)
    except Exception as exc:
        return _error(f"Prediction error: {exc}", 500)

    return jsonify({
        "source":           "manual_input",
        "moisture":         round(moisture, 4),
        "vibration":        round(vibration, 4),
        "prediction":       result["prediction"],
        "probability":      result["probability"],
        "safety_triggered": result.get("safety_triggered", False),
        "timestamp":        _timestamp(),
    })


@app.route("/predict-advanced", methods=["POST"])
def predict_advanced_route():
    """
    POST /predict-advanced
    Full-feature prediction using all 9 dataset columns.

    Body (JSON):
        {
            "rainfall_mm":          float,
            "slope_angle":          float,
            "soil_saturation":      float,
            "vegetation_cover":     float,
            "earthquake_activity":  float,
            "proximity_to_water":   float,
            "soil_type_gravel":     int (0 or 1),
            "soil_type_sand":       int (0 or 1),
            "soil_type_silt":       int (0 or 1)
        }
    """
    body = request.get_json(silent=True)
    if not body:
        return _error("Request body must be valid JSON.")

    required_fields = [
        "rainfall_mm", "slope_angle", "soil_saturation", "vegetation_cover",
        "earthquake_activity", "proximity_to_water",
        "soil_type_gravel", "soil_type_sand", "soil_type_silt",
    ]
    missing = [f for f in required_fields if f not in body]
    if missing:
        return _error(f"Missing required fields: {missing}")

    try:
        values = {f: float(body[f]) for f in required_fields}
    except (TypeError, ValueError) as exc:
        return _error(f"All fields must be numeric: {exc}")

    # One-hot sanity check
    for soil_field in ("soil_type_gravel", "soil_type_sand", "soil_type_silt"):
        if values[soil_field] not in (0.0, 1.0):
            return _error(f"'{soil_field}' must be 0 or 1, got {values[soil_field]}.")

    try:
        result = predict_advanced(**{f: values[f] for f in required_fields})
    except Exception as exc:
        return _error(f"Prediction error: {exc}", 500)

    return jsonify({
        "source":      "advanced_model",
        "input":       values,
        "prediction":  result["prediction"],
        "probability": result["probability"],
        "timestamp":   _timestamp(),
    })


# ── Error handlers ────────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(exc):
    return _error(f"Route not found: {request.path}", 404)


@app.errorhandler(405)
def method_not_allowed(exc):
    return _error(f"Method '{request.method}' not allowed on {request.path}.", 405)


@app.errorhandler(500)
def internal_error(exc):
    log.exception("Unhandled server error")
    return _error("Internal server error.", 500)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info("Starting Landslide Risk Prediction API on %s:%s", FLASK_HOST, FLASK_PORT)
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
