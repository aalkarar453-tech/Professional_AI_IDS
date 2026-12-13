"""Evaluation and report generation."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

def evaluate_model(model, X_test, y_test, model_name, report_dir: Path):
    report_dir.mkdir(parents=True, exist_ok=True)
    predictions = model.predict(X_test)

    average = "binary" if len(pd.Series(y_test).unique()) == 2 else "weighted"
    metrics = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, average=average, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, average=average, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, average=average, zero_division=0)),
    }

    labels = sorted(pd.Series(y_test).unique(), key=lambda x: str(x))
    cm = confusion_matrix(y_test, predictions, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title(f"{model_name} - Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(len(labels)), labels=[str(x) for x in labels], rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels=[str(x) for x in labels])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(report_dir / f"{model_name.lower()}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    (report_dir / f"{model_name.lower()}_classification_report.txt").write_text(
        classification_report(y_test, predictions, zero_division=0),
        encoding="utf-8"
    )
    return metrics
