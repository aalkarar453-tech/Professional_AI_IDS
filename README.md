# Professional AI-IDS

Machine-learning intrusion detection prototype using CIC-IDS2017.

## Components
- Data ingestion for CIC-IDS2017 CSV files
- Numeric feature cleaning
- Binary (BENIGN vs ATTACK) or multiclass target mode
- Random Forest and XGBoost training
- Confusion matrices, classification reports, and JSON metrics
- Saved model artifacts and CSV prediction utility

## Important research notes
- This is an offline dataset-based research prototype, not a production network sensor.
- Numeric flow features are used; identifiers and timestamps are excluded.
- A random stratified split is provided for an initial baseline. For stronger research claims,
  add day-based or scenario-based holdout evaluation to reduce temporal/source leakage.
- The default loader reads up to 100,000 rows per CSV file to control memory. Set
  `AI_IDS_MAX_ROWS_PER_FILE=0` to read full files when resources permit.
- Binary mode maps BENIGN to 0 and every other label to 1.
- Do not commit CIC-IDS2017 data, credentials, or trained model files to a public repository.

- ## 📊 Latest Results
* **Best Model:** XGBoost
* **Accuracy:** 99.86%
* **Recall:** 99.94%
* **F1 Score:** 0.9952

## Local/Colab setup

Install:
```bash
pip install -r requirements.txt
```

Place CIC-IDS2017 CSV files under `data/` (or set `AI_IDS_DATA_DIR`).

Train:
```bash
python -m src.train
```

Predict:
```bash
python -m src.predict --input data/new_flows.csv --model models/randomforest_ids.joblib
```

## Colab
Clone the repository, mount Google Drive, copy/extract the dataset to a Drive folder,
then set `AI_IDS_DATA_DIR` to that folder and run `python -m src.train`.

## GitHub
Keep `data/`, `models/`, and generated reports out of Git. Push source code and notebooks only.
