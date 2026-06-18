"""
ml_predictor.py
----------------
Loads the trained Logistic Regression model (see train_model.py) and
exposes a predict_diabetes_ml() function that mirrors the signature/style
of the existing rule-based predict_diabetes() in app.py, so it's a
drop-in addition.

This satisfies the task requirement to use "any suitable... custom ML
model... for the prediction process" (Task 1 brief), in addition to the
existing rule-based clinical scoring logic.

Usage in app.py:
    from ml_predictor import predict_diabetes_ml, ML_AVAILABLE

    if ML_AVAILABLE:
        ml_remark, ml_risk, ml_prob = predict_diabetes_ml(
            glucose, bp, bmi, pedigree, age
        )
"""

import json
import os

MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "diabetes_model.joblib")
DEFAULTS_PATH = os.path.join(MODEL_DIR, "feature_defaults.json")

ML_AVAILABLE = False
_model = None
_feature_defaults = {"Pregnancies": 3.0, "SkinThickness": 25.0, "Insulin": 80.0}

try:
    import joblib

    if os.path.exists(MODEL_PATH):
        _model = joblib.load(MODEL_PATH)
        ML_AVAILABLE = True

        if os.path.exists(DEFAULTS_PATH):
            with open(DEFAULTS_PATH, "r") as f:
                _feature_defaults = json.load(f)
except Exception as e:
    print(f"[ml_predictor] Model could not be loaded: {e}")
    ML_AVAILABLE = False


def predict_diabetes_ml(glucose, bp, bmi, pedigree, age):
    """
    Returns (remark, risk_level, probability) using the trained model.

    Falls back gracefully — callers should check ML_AVAILABLE first, or
    catch the RuntimeError this raises if the model wasn't loaded.
    """
    if not ML_AVAILABLE or _model is None:
        raise RuntimeError(
            "ML model not available. Run train_model.py first to generate "
            "model/diabetes_model.joblib."
        )

    import pandas as pd

    row = {
        "Pregnancies": _feature_defaults.get("Pregnancies", 3.0),
        "Glucose": float(glucose) if glucose else 0.0,
        "BloodPressure": float(bp) if bp else 70.0,
        "SkinThickness": _feature_defaults.get("SkinThickness", 25.0),
        "Insulin": _feature_defaults.get("Insulin", 80.0),
        "BMI": float(bmi) if bmi else 25.0,
        "DiabetesPedigreeFunction": float(pedigree) if pedigree else 0.2,
        "Age": float(age) if age else 30.0,
    }
    X = pd.DataFrame([row])

    proba = float(_model.predict_proba(X)[0, 1])  # probability of diabetes risk

    if proba >= 0.66:
        risk = "HIGH"
    elif proba >= 0.33:
        risk = "MODERATE"
    else:
        risk = "LOW"

    remark = (
        f"ML model prediction: {risk} risk (probability: {proba:.0%}). "
        f"Based on glucose, BMI, blood pressure, family history, and age."
    )

    return remark, risk, round(proba, 4)
