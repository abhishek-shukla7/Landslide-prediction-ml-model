"""
generate_model.py — Train and save ML models for Landslide Risk Prediction.

Models produced:
  • model/model.pkl          — IoT model  (moisture + vibration only)
  • model/advanced_model.pkl — Advanced model (all 9 features)

Run once before starting the Flask server:
    python generate_model.py
"""

import os
import logging
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

from config import (
    DATASET_PATH,
    IOT_MODEL_PATH,
    ADVANCED_MODEL_PATH,
    MODEL_DIR,
)

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the landslide dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")
    df = pd.read_csv(path)
    log.info("Dataset loaded — shape: %s", df.shape)
    required = {
        "Rainfall_mm", "Slope_Angle", "Soil_Saturation", "Vegetation_Cover",
        "Earthquake_Activity", "Proximity_to_Water", "Landslide",
        "Soil_Type_Gravel", "Soil_Type_Sand", "Soil_Type_Silt",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if df["Landslide"].isna().any():
        raise ValueError("Target column 'Landslide' contains NaN values.")
    return df


def select_best_model(X_train, y_train) -> Pipeline:
    """
    Train Logistic Regression and Random Forest, select the better one
    by 5-fold cross-validated ROC-AUC.
    Returns a fitted Pipeline (scaler + best classifier).
    """
    candidates = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=4,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }

    best_name, best_score, best_clf = None, -1.0, None
    for name, clf in candidates.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1)
        mean_auc = scores.mean()
        log.info("  %-22s CV AUC = %.4f ± %.4f", name, mean_auc, scores.std())
        if mean_auc > best_score:
            best_score = mean_auc
            best_name  = name
            best_clf   = clf

    log.info("Selected: %s (CV AUC = %.4f)", best_name, best_score)
    final_pipe = Pipeline([("scaler", StandardScaler()), ("clf", best_clf)])
    final_pipe.fit(X_train, y_train)
    return final_pipe


def evaluate(pipe: Pipeline, X_test, y_test, label: str) -> None:
    """Log test-set metrics for a fitted pipeline."""
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)
    log.info("── %s test metrics ──────────────────────────", label)
    log.info("ROC-AUC : %.4f", auc)
    log.info("\n%s", classification_report(y_test, y_pred, target_names=["SAFE", "HIGH RISK"]))


def save_model(pipe: Pipeline, path: str) -> None:
    """Pickle a trained pipeline to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(pipe, f)
    log.info("Model saved → %s", path)


# ── IoT model (2 features: moisture + vibration proxy) ───────────────────────

def train_iot_model(df: pd.DataFrame) -> None:
    """
    Train on IoT-relevant features:
      • Soil_Saturation    → maps to normalised moisture
      • Earthquake_Activity → maps to normalised vibration
    """
    log.info("═══ Training IoT model ═══")
    FEATURES = ["Soil_Saturation", "Earthquake_Activity"]
    TARGET   = "Landslide"

    X = df[FEATURES].values
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipe = select_best_model(X_train, y_train)
    evaluate(pipe, X_test, y_test, "IoT model")
    save_model(pipe, IOT_MODEL_PATH)


# ── Advanced model (all 9 features) ─────────────────────────────────────────

def train_advanced_model(df: pd.DataFrame) -> None:
    """Train on the full feature set."""
    log.info("═══ Training Advanced model ═══")
    FEATURES = [
        "Rainfall_mm",
        "Slope_Angle",
        "Soil_Saturation",
        "Vegetation_Cover",
        "Earthquake_Activity",
        "Proximity_to_Water",
        "Soil_Type_Gravel",
        "Soil_Type_Sand",
        "Soil_Type_Silt",
    ]
    TARGET = "Landslide"

    X = df[FEATURES].values
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipe = select_best_model(X_train, y_train)
    evaluate(pipe, X_test, y_test, "Advanced model")
    save_model(pipe, ADVANCED_MODEL_PATH)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info("Loading dataset from: %s", DATASET_PATH)
    df = load_dataset(DATASET_PATH)
    log.info("Class distribution:\n%s", df["Landslide"].value_counts().to_string())

    train_iot_model(df)
    train_advanced_model(df)

    log.info("All models trained and saved successfully.")
    log.info("  IoT model      → %s", IOT_MODEL_PATH)
    log.info("  Advanced model → %s", ADVANCED_MODEL_PATH)