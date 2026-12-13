"""Train and compare Random Forest and XGBoost on CIC-IDS2017."""
import json
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier

from .config import (
    DATA_DIR, MODEL_DIR, REPORT_DIR, TEST_SIZE, RANDOM_STATE,
    N_ESTIMATORS, TASK_MODE, MAX_ROWS_PER_FILE
)
from .data_loader import load_dataset
from .preprocessing import clean_feature_frame
from .evaluate import evaluate_model

warnings.filterwarnings("ignore")

def main():
    X, y, source_files = load_dataset(DATA_DIR, MAX_ROWS_PER_FILE)
    X = clean_feature_frame(X)

    # Drop constant columns before splitting; this is unsupervised and does not
    # use target labels. Imputation remains inside the training pipelines.
    nonconstant = X.nunique(dropna=True)
    X = X.loc[:, nonconstant[nonconstant > 1].index]
    if X.shape[1] == 0:
        raise ValueError("No useful features remain.")

    # Stratification requires at least two examples in every class.
    counts = y.value_counts()
    if (counts < 2).any():
        raise ValueError("At least one class has fewer than two rows; increase the data sample.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced_subsample",
            min_samples_leaf=2
        ),
        "XGBoost": XGBClassifier(
            n_estimators=min(N_ESTIMATORS, 300),
            max_depth=8,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic" if TASK_MODE == "binary" else "multi:softprob",
            eval_metric="logloss" if TASK_MODE == "binary" else "mlogloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

    results = []
    best_score = -1
    best_name = None

    for name, estimator in models.items():
        print(f"\nTraining {name}...")
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", estimator)
        ])

        # Balanced sample weights help with class imbalance.
        sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
        try:
            pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)
        except TypeError:
            pipeline.fit(X_train, y_train)

        metrics = evaluate_model(pipeline, X_test, y_test, name, REPORT_DIR)
        metrics["train_rows"] = int(len(X_train))
        metrics["test_rows"] = int(len(X_test))
        metrics["feature_count"] = int(X.shape[1])
        results.append(metrics)

        artifact = {
            "pipeline": pipeline,
            "feature_names": list(X.columns),
            "task_mode": TASK_MODE,
            "model_name": name,
            "source_dataset": "CIC-IDS2017"
        }
        joblib.dump(artifact, MODEL_DIR / f"{name.lower()}_ids.joblib")
        print(json.dumps(metrics, indent=2))

        if metrics["f1"] > best_score:
            best_score = metrics["f1"]
            best_name = name

    summary = {
        "task_mode": TASK_MODE,
        "best_model": best_name,
        "models": results,
        "source_files": [Path(p).name for p in source_files]
    }
    (REPORT_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nTraining completed.")
    print("Best model by F1:", best_name)
    print("Models saved to:", MODEL_DIR)
    print("Reports saved to:", REPORT_DIR)

if __name__ == "__main__":
    main()
