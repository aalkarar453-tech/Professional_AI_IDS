"""Preprocessing helpers. Imputation is fitted inside each training pipeline."""
import pandas as pd

def clean_feature_frame(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X.columns = [str(c).strip() for c in X.columns]
    X = X.replace([float("inf"), float("-inf")], pd.NA)
    # Convert numeric-like columns safely; non-numeric values become missing.
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.dropna(axis=1, how="all")
    return X
