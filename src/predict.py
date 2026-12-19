"""Run predictions on a new CIC-style flow CSV using a saved model."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV containing numeric flow features")
    parser.add_argument("--model", default="models/randomforest_ids.joblib")
    parser.add_argument("--output", default="reports/predictions.csv")
    args = parser.parse_args()

    artifact = joblib.load(args.model)
    pipeline = artifact["pipeline"]
    features = artifact["feature_names"]

    frame = pd.read_csv(args.input, low_memory=False)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.fillna(0)
    frame.columns = [str(c).strip() for c in frame.columns]
    X = frame.reindex(columns=features)
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    predictions = pipeline.predict(X)
    result = pd.DataFrame({"prediction": predictions})
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X)
        result["confidence"] = probabilities.max(axis=1)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.head(10))
    print(f"Saved predictions to {args.output}")

if __name__ == "__main__":
    main()
