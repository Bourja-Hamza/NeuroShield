import numpy as np
import pandas as pd

from behavior_collector import FEATURES, COLUMNS


# ==========================================
# 1. Data Validation
# ==========================================

def clean_dataset(df):

    df = df.copy()

    missing = set(COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[COLUMNS].copy()

    if df.isnull().any().any():
        raise ValueError("Missing values detected")

    numeric_columns = [
        *FEATURES,
        "interval_seconds",
        "label"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    values = df[numeric_columns].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError("Non-finite values detected")

    if (df[FEATURES] < 0).any().any():
        raise ValueError("Negative metrics detected")

    if (df[["cpu_percent", "ram_percent"]] > 100).any().any():
        raise ValueError("Invalid percentage")

    if not df["label"].isin([0, 1]).all():
        raise ValueError("Invalid labels")

    if (df["interval_seconds"] <= 0).any():
        raise ValueError("Invalid sample interval")

    if df["session_id"].nunique() != 1:
        raise ValueError("Invalid session")

    if df["scenario"].nunique() != 1:
        raise ValueError("Mixed scenarios")

    if df["label"].nunique() != 1:
        raise ValueError("Mixed session labels")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="raise"
    )

    if df["timestamp"].isna().any():
        raise ValueError("Invalid timestamp")

    df = df.sort_values("timestamp")

    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps")

    return df.reset_index(drop=True)


# ==========================================
# 2. Sample Interval Filtering
# ==========================================

def filter_intervals(df):

    df = df.copy()

    df = df[
        df["interval_seconds"].between(0.8, 1.5)
    ]

    return df.reset_index(drop=True)


# ==========================================
# 3. Feature Selection
# ==========================================

def extract_features(df):

    return df[FEATURES].astype(float).copy()


# ==========================================
# 4. Label Extraction
# ==========================================

def extract_labels(df):

    return df["label"].astype(int).copy()
