"""Generate an interactive HTML security dashboard for the AI-IDS project."""

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def resolve_report_dir() -> Path:
    env_dir = os.environ.get("AI_IDS_REPORT_DIR")
    if env_dir:
        return Path(env_dir)
    colab_default = Path("/content/drive/MyDrive/AI_IDS/reports")
    if colab_default.exists():
        return colab_default
    return Path("reports")


def build_dashboard(report_dir: Path) -> Path:
    summary_path = report_dir / "training_summary.json"
    pred_path = report_dir / "predictions_mixed.csv"

    if not summary_path.exists():
        raise FileNotFoundError(f"Missing training summary: {summary_path}")
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {pred_path}")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    pred_df = pd.read_csv(pred_path)
    models = summary.get("models", [])
    best_model_name = summary.get("best_model", "N/A")
    best_metrics = next(
        (m for m in models if m["model"] == best_model_name),
        models[0] if models else {},
    )

    total_flows = len(pred_df)
    attacks = int((pred_df["prediction"] == 1).sum())
    benign = int((pred_df["prediction"] == 0).sum())
    avg_conf = float(pred_df["confidence"].mean())

    # 1. Model comparison
    model_names = [m["model"] for m in models]
    metrics = ["accuracy", "precision", "recall", "f1"]

    fig_metrics = go.Figure()
    for metric in metrics:
        fig_metrics.add_trace(
            go.Bar(
                name=metric.capitalize(),
                x=model_names,
                y=[m[metric] for m in models],
                text=[f"{m[metric]:.4f}" for m in models],
                textposition="auto",
            )
        )
    fig_metrics.update_layout(
        title="📊 Model Performance Comparison",
        barmode="group",
        yaxis=dict(range=[0.98, 1.002], title="Score"),
        template="plotly_dark",
    )

    # 2. Traffic classification distribution
    label_counts = pd.DataFrame(
        {
            "Type": ["BENIGN (طبيعي)", "ATTACK (هجوم)"],
            "Count": [benign, attacks],
        }
    )
    fig_pie = px.pie(
        label_counts,
        values="Count",
        names="Type",
        title="🛡️ Traffic Classification Distribution",
        color="Type",
        color_discrete_map={"BENIGN (طبيعي)": "#2ecc71", "ATTACK (هجوم)": "#e74c3c"},
        template="plotly_dark",
        hole=0.4,
    )

    # 3. Confidence distribution
    fig_conf = px.histogram(
        pred_df,
        x="confidence",
        color="prediction",
        nbins=30,
        title="📈 Prediction Confidence Distribution",
        labels={
            "prediction": "Class (0=Benign, 1=Attack)",
            "confidence": "Confidence",
        },
        color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
        template="plotly_dark",
    )

    dashboard = make_subplots(
        rows=2,
        cols=2,
        specs=[
            [{"type": "xy"}, {"type": "domain"}],
            [{"type": "xy", "colspan": 2}, None],
        ],
        subplot_titles=(
            "Model Metrics Comparison",
            "Attack vs Benign",
            "Confidence Score Distribution",
        ),
        vertical_spacing=0.12,
    )

    for trace in fig_metrics.data:
        dashboard.add_trace(trace, row=1, col=1)
    for trace in fig_pie.data:
        dashboard.add_trace(trace, row=1, col=2)
    for trace in fig_conf.data:
        dashboard.add_trace(trace, row=2, col=1)

    dashboard.add_annotation(
        text=(
            f"<b>🏆 Best Model:</b> {best_model_name}   |   "
            f"<b>Accuracy:</b> {best_metrics.get('accuracy', 0):.4f}   |   "
            f"<b>Recall:</b> {best_metrics.get('recall', 0):.4f}   |   "
            f"<b>F1-Score:</b> {best_metrics.get('f1', 0):.4f}   |   "
            f"<b>Analyzed Flows:</b> {total_flows}   |   "
            f"<b>Attacks Detected:</b> {attacks}   |   "
            f"<b>Avg Confidence:</b> {avg_conf:.4f}"
        ),
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.14,
        showarrow=False,
        font=dict(size=14, color="#00e5ff"),
        align="center",
    )

    dashboard.update_layout(
        height=850,
        title_text="🚨 Professional AI-IDS — Security Operations Dashboard",
        template="plotly_dark",
        legend=dict(
            orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5
        ),
    )

    output_path = report_dir / "security_dashboard.html"
    dashboard.write_html(str(output_path))
    return output_path


def main() -> None:
    report_dir = resolve_report_dir()
    out = build_dashboard(report_dir)
    print(f"✅ Dashboard generated successfully: {out}")


if __name__ == "__main__":
    main()
