"""Prediction helpers for the original Stage 3 pipeline."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["variance", "skew", "curtosis", "entropy"]
LABELS = {0: "Thật", 1: "Giả"}

def load_model():
    # Only load the trusted, supplied Stage 3 model. Never load an uploaded pickle.
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("Tên hoặc thứ tự đặc trưng của model không khớp.")
    return model

def prepare_features(frame):
    df = frame.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()
    for old, new in [("skewness", "skew"), ("kurtosis", "curtosis")]:
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})
    if df.columns.duplicated().any():
        raise ValueError("CSV có tên cột trùng nhau.")
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError("Thiếu cột: " + ", ".join(missing))
    if df.empty:
        raise ValueError("CSV không có bản ghi.")
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        invalid = X.index[~np.isfinite(X.to_numpy(dtype=float)).all(axis=1)]
        raise ValueError("Có giá trị thiếu, không phải số, hoặc vô hạn ở dòng dữ liệu: " +
                         ", ".join(str(i + 1) for i in invalid[:10]))
    return X.astype(float)

def predict_frame(model, frame):
    X = prepare_features(frame)
    labels = model.predict(X)
    probs = model.predict_proba(X)
    p = {int(c): probs[:, i] for i, c in enumerate(model.classes_)}
    result = frame.copy()
    result["predicted_class"] = labels
    result["prediction"] = [LABELS[int(c)] for c in labels]
    result["probability_genuine"] = p[0]
    result["probability_fake"] = p[1]
    result["prediction_probability"] = [p[int(c)][i] for i, c in enumerate(labels)]
    return result
