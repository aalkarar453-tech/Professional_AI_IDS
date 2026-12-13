"""Central configuration for the AI-IDS project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("AI_IDS_DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("AI_IDS_MODEL_DIR", ROOT / "models"))
REPORT_DIR = Path(os.getenv("AI_IDS_REPORT_DIR", ROOT / "reports"))

# binary: BENIGN vs ATTACK. multiclass: retain original CIC-IDS2017 labels.
TASK_MODE = os.getenv("AI_IDS_TASK_MODE", "binary").strip().lower()

# To keep Colab memory use predictable, read at most this many rows from each CSV.
# Set to 0 to read every row (requires sufficient RAM).
MAX_ROWS_PER_FILE = int(os.getenv("AI_IDS_MAX_ROWS_PER_FILE", "100000"))
TEST_SIZE = float(os.getenv("AI_IDS_TEST_SIZE", "0.20"))
RANDOM_STATE = int(os.getenv("AI_IDS_RANDOM_STATE", "42"))
N_ESTIMATORS = int(os.getenv("AI_IDS_N_ESTIMATORS", "300"))

for directory in (MODEL_DIR, REPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
