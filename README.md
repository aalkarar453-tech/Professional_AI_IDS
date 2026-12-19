# 🚨 Professional AI-IDS

**Machine-Learning Intrusion Detection System prototype using the CIC-IDS2017 dataset.**

An end-to-end, modular Intrusion Detection System (IDS) built with Python, Scikit-learn, XGBoost, and Plotly. Designed to train, evaluate, predict network flow attacks, and generate an interactive security dashboard.

---

## 📊 Latest Results (Binary Classification: BENIGN vs ATTACK)

Trained on CIC-IDS2017 network flow CSVs (capped at 100,000 rows per file for memory efficiency):

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.9984 | 0.9910 | 0.9982 | 0.9946 |
| **XGBoost (Best)** | **0.9986** | **0.9911** | **0.9994** | **0.9952** |

- **Best Model Selected:** `XGBoost` (based on F1-Score)
- **Prediction Engine Test (Mixed 2,000 flows: 1,000 benign + 1,000 attacks):**
  - Benign detected: `1000` (avg confidence `0.9997`)
  - Attacks detected: `1000` (avg confidence `0.9999`)

---

## 🏗️ Project Structure

```text
Professional_AI_IDS/
├── notebooks/
│   └── AI_IDS_Training.ipynb      # Google Colab training workflow
├── src/
│   ├── __init__.py
│   ├── config.py                  # Paths & environment configuration
│   ├── data_loader.py             # CIC-IDS2017 CSV loading
│   ├── preprocessing.py           # Cleaning & label handling
│   ├── feature_engineering.py     # Feature alignment & transformation
│   ├── train.py                   # Train Random Forest & XGBoost
│   ├── evaluate.py                # Metrics, reports, confusion matrix
│   ├── predict.py                 # Inference engine on new flow CSVs
│   └── dashboard.py               # Interactive Security Dashboard generator
├── models/                        # Saved models (.joblib) [ignored by git]
├── data/                          # Raw dataset [ignored by git]
├── reports/                       # Metrics & dashboard HTML [ignored by git]
├── requirements.txt
├── .gitignore
├── README.md
└── run_local.bat
