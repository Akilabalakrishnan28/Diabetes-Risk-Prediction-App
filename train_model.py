"""
train_model.py
----------------
Trains a simple, explainable ML model (Logistic Regression) on the public
Pima Indians Diabetes Dataset and saves it to disk for use by app.py.

Run this ONCE before starting the Streamlit app:
    python train_model.py

This will create:
    model/diabetes_model.joblib   -> trained scikit-learn pipeline
    model/model_metrics.json      -> accuracy / metrics for your records or demo video

Dataset source (public, no API key required):
    https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv

Original features in the dataset (in order):
    Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
    DiabetesPedigreeFunction, Age, Outcome (0 = no diabetes, 1 = diabetes)

We map this to the fields already collected in app.py:
    Glucose            -> glucose
    BloodPressure      -> blood_pressure
    BMI                -> bmi
    DiabetesPedigree   -> diabetes_pedigree
    Age                -> age
    (Pregnancies, SkinThickness, Insulin are part of the original dataset
     and are kept as model inputs with neutral/median defaults if not
     collected from the user, since the model was trained expecting them.)
"""

import json
import os
import urllib.request

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
]
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "diabetes_model.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")
DEFAULTS_PATH = os.path.join(MODEL_DIR, "feature_defaults.json")


def load_dataset():
    """
    Try to download the real public dataset. If there is no internet
    access (e.g. running in a sandboxed environment), fall back to a
    synthetic dataset generated from medically realistic distributions
    so the script still runs end-to-end.
    """
    try:
        print(f"Downloading dataset from {DATA_URL} ...")
        with urllib.request.urlopen(DATA_URL, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
        from io import StringIO
        df = pd.read_csv(StringIO(raw), header=None, names=COLUMNS)
        print(f"Downloaded {len(df)} rows from public dataset.")
        return df
    except Exception as e:
        print(f"Could not download dataset ({e}). Generating a synthetic dataset instead.")
        return generate_synthetic_dataset()


def generate_synthetic_dataset(n=768, seed=42):
    """
    Fallback synthetic dataset, built using clinically plausible
    distributions, used ONLY if the real public dataset cannot be reached.
    Clearly label this in your demo video if you end up using it.
    """
    rng = np.random.default_rng(seed)

    glucose = rng.normal(120, 30, n).clip(50, 250)
    bmi = rng.normal(31, 7, n).clip(15, 60)
    age = rng.integers(21, 80, n)
    bp = rng.normal(70, 12, n).clip(40, 120)
    pedigree = rng.exponential(0.4, n).clip(0.05, 2.5)
    pregnancies = rng.integers(0, 10, n)
    skin = rng.normal(25, 10, n).clip(0, 60)
    insulin = rng.normal(80, 60, n).clip(0, 400)

    # Construct a risk score similar to real clinical risk factors, then
    # convert to a probability and sample a binary outcome - this keeps
    # relationships between features and the label realistic.
    risk = (
        0.04 * (glucose - 100)
        + 0.08 * (bmi - 25)
        + 0.02 * (age - 30)
        + 1.5 * pedigree
        + 0.01 * (bp - 70)
    )
    prob = 1 / (1 + np.exp(-(risk - 3) / 4))
    outcome = rng.binomial(1, prob)

    df = pd.DataFrame({
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": bp,
        "SkinThickness": skin,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": pedigree,
        "Age": age,
        "Outcome": outcome,
    })
    print(f"Generated {len(df)} synthetic rows.")
    return df


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_dataset()

    # Basic cleaning: in the original dataset, 0 is used as a missing-value
    # placeholder for some clinical columns. Replace with column median.
    cols_with_invalid_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in cols_with_invalid_zero:
        median_val = df.loc[df[col] != 0, col].median()
        df[col] = df[col].replace(0, median_val)

    feature_cols = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
    ]
    X = df[feature_cols]
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    try:
        auc = roc_auc_score(y_test, y_proba)
    except Exception:
        auc = None

    print("\n=== Model Evaluation ===")
    print(f"Accuracy: {acc:.3f}")
    if auc is not None:
        print(f"ROC AUC:  {auc:.3f}")
    print(classification_report(y_test, y_pred))

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nSaved trained model to: {MODEL_PATH}")

    metrics = {
        "accuracy": round(float(acc), 4),
        "roc_auc": round(float(auc), 4) if auc is not None else None,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features": feature_cols,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to: {METRICS_PATH}")

    # Save median defaults for features the Streamlit app does NOT collect
    # directly (Pregnancies, SkinThickness, Insulin), so app.py can fill
    # them in automatically without asking the user for irrelevant fields.
    defaults = {
        "Pregnancies": float(X_train["Pregnancies"].median()),
        "SkinThickness": float(X_train["SkinThickness"].median()),
        "Insulin": float(X_train["Insulin"].median()),
    }
    with open(DEFAULTS_PATH, "w") as f:
        json.dump(defaults, f, indent=2)
    print(f"Saved feature defaults to: {DEFAULTS_PATH}")


if __name__ == "__main__":
    main()
