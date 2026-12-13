"""Load CIC-IDS2017 CSV files and create binary or multiclass targets."""
from pathlib import Path
import glob
import pandas as pd
from .config import DATA_DIR, MAX_ROWS_PER_FILE, TASK_MODE

LABEL_CANDIDATES = ("label", " Label", " Label ")

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df

def find_csv_files(data_dir: Path = DATA_DIR):
    patterns = [
        str(data_dir / "**" / "*.csv"),
        str(data_dir / "*.csv"),
    ]
    found = set()
    for pattern in patterns:
        found.update(glob.glob(pattern, recursive=True))
    return sorted(found)

def load_dataset(data_dir: Path = DATA_DIR, max_rows_per_file: int = MAX_ROWS_PER_FILE):
    files = find_csv_files(Path(data_dir))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found under {data_dir}. Put CIC-IDS2017 CSV files there."
        )

    frames = []
    for path in files:
        print(f"Reading: {Path(path).name}")
        kwargs = {}
        if max_rows_per_file > 0:
            kwargs["nrows"] = max_rows_per_file
        frame = pd.read_csv(path, low_memory=False, **kwargs)
        frame = normalize_columns(frame)
        label_col = next((c for c in frame.columns if c.lower() == "label"), None)
        if label_col is None:
            print(f"  Skipped: no Label column in {Path(path).name}")
            continue
        frame = frame.rename(columns={label_col: "Label"})
        frames.append(frame)

    if not frames:
        raise ValueError("No usable CSV files with a Label column were found.")

    data = pd.concat(frames, ignore_index=True, sort=False)
    data["Label"] = data["Label"].astype(str).str.strip()
    data = data[data["Label"].notna()]
    data = data[data["Label"].str.lower() != "nan"]

    if TASK_MODE == "binary":
        data["Target"] = (data["Label"].str.upper() != "BENIGN").astype("int8")
        target = data["Target"]
        print("Task mode: binary (0=BENIGN, 1=ATTACK)")
    elif TASK_MODE == "multiclass":
        target = data["Label"].astype(str)
        print("Task mode: multiclass")
    else:
        raise ValueError("AI_IDS_TASK_MODE must be 'binary' or 'multiclass'.")

    # Keep numeric network-flow features only. Text identifiers and timestamps
    # are excluded to reduce leakage and avoid high-cardinality identifiers.
    features = data.drop(columns=["Label", "Target"], errors="ignore")
    features = features.select_dtypes(include=["number", "bool"]).copy()
    features = features.replace([float("inf"), float("-inf")], pd.NA)

    # Drop columns that contain no usable values.
    features = features.dropna(axis=1, how="all")
    if features.empty:
        raise ValueError("No numeric feature columns remain after loading.")

    print(f"Rows: {len(features):,}")
    print(f"Numeric features: {features.shape[1]}")
    print("Target distribution:")
    print(target.value_counts().head(20))
    return features, target, files
