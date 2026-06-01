"""Audio quality classifier: load trained model and predict."""
import os
import joblib
import numpy as np
from pathlib import Path
from utils.features import extract_features

MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_PATH = MODEL_DIR / "audio_classifier.joblib"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
LABELS_PATH = MODEL_DIR / "labels.joblib"

DEFAULT_LABELS = ["Standard", "Dialect", "Noisy"]


def load_model():
    """Load trained model, scaler, and label order."""
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return None, None, DEFAULT_LABELS
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    labels = joblib.load(LABELS_PATH) if LABELS_PATH.exists() else DEFAULT_LABELS
    return model, scaler, labels


def predict(filepath):
    """
    Predict audio class from file.
    Returns: {label, confidence, probabilities, features}
    """
    model, scaler, labels = load_model()
    if model is None:
        return {
            "label": "Model not trained",
            "confidence": 0,
            "probabilities": {},
            "features": None,
        }

    feats = extract_features(filepath)
    X = np.concatenate([feats["mfcc"], [
        feats["spectral_centroid"],
        feats["spectral_bandwidth"],
        feats["zero_crossing_rate"],
        feats["rms_energy"],
    ]]).reshape(1, -1)

    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[0]
    pred_idx = model.predict(X_scaled)[0]

    prob_dict = {}
    for i, lbl in enumerate(labels):
        if i < len(probs):
            prob_dict[lbl] = round(float(probs[i]), 3)
    # Fill missing labels with 0
    for lbl in DEFAULT_LABELS:
        if lbl not in prob_dict:
            prob_dict[lbl] = 0.0

    predicted_label = labels[pred_idx] if pred_idx < len(labels) else "Unknown"

    return {
        "label": predicted_label,
        "confidence": round(float(max(probs)), 3),
        "probabilities": prob_dict,
        "features": feats,
    }
