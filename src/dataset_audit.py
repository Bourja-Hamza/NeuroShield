
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_collector import FEATURES, COLUMNS


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"


def audit_datasets():

    files = sorted(DATA_DIR.glob("session_*.csv"))

    if not files:
        raise SystemExit(
            "[ERROR] No raw sessions in data/raw. Follow the collection instructions in README.md."
        )

    datasets = []

    for path in files:

        try:

            df = pd.read_csv(path)

            if df.empty:
                raise ValueError("Empty dataset")

            missing = set(COLUMNS) - set(df.columns)

            if missing:
                raise ValueError(f"Missing columns: {missing}")

            if df[COLUMNS].isnull().any().any():
                raise ValueError("Missing values detected")

            values = df[FEATURES].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError("Invalid numeric values")

            if (values < 0).any():
                raise ValueError("Negative metrics detected")

            if (df[["cpu_percent", "ram_percent"]] > 100).any().any():
                raise ValueError("Invalid percentage")

            if not df["label"].isin([0, 1]).all():
                raise ValueError("Invalid labels")

            if df["session_id"].nunique() != 1:
                raise ValueError("Invalid session ID")

            if df["scenario"].nunique() != 1:
                raise ValueError("Mixed scenarios")

            print(
                f"[OK] {path.name} | "
                f"{df['scenario'].iloc[0]} | "
                f"{len(df)} observations"
            )

            datasets.append(df)

        except (ValueError, TypeError, OSError) as error:

            print(f"[ERROR] {path.name}: {error}")

    if not datasets:
        raise SystemExit("[ERROR] No valid datasets")

    dataset = pd.concat(
        datasets,
        ignore_index=True
    )

    print("\n=== NEUROSHIELD DATASET AUDIT ===")

    print("Total files:", len(files))
    print("Valid files:", len(datasets))
    print("Invalid files:", len(files) - len(datasets))

    print("Total observations:", len(dataset))
    print("Total sessions:", dataset["session_id"].nunique())
    print("Number of features:", len(FEATURES))

    print("\n=== SCENARIO DISTRIBUTION ===")

    summary = dataset.groupby("scenario").agg(
        observations=("timestamp", "count"),
        sessions=("session_id", "nunique"),
        duration_seconds=("interval_seconds", "sum")
    )

    print(summary.round(2).to_string())

    print("\n=== LABEL DISTRIBUTION ===")

    print(dataset["label"].value_counts())

    print("\n=== FEATURE STATISTICS ===")

    print(dataset[FEATURES].describe().round(2))

    print("\n=== FILE CREATION EVENTS ===")

    print(
        "Intervals with file creation:",
        (dataset["files_per_second"] > 0).sum()
    )

    print("\n=== MISSING VALUES ===")

    print(dataset.isnull().sum())

    # Verification des objectifs de collecte

    print("\n=== COLLECTION PROGRESS ===")

    scenarios = [
        "idle",
        "browsing",
        "development",
        "file_activity"
    ]

    for scenario in scenarios:

        subset = dataset[
            (dataset["scenario"] == scenario)
            & (dataset["label"] == 0)
        ]

        count = subset["session_id"].nunique()

        remaining = max(0, 3 - count)

        status = "COMPLETE" if remaining == 0 else "INCOMPLETE"

        print(
            f"{scenario:15s} | "
            f"{count}/3 sessions | "
            f"Remaining: {remaining} | "
            f"{status}"
        )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(
        REPORT_DIR / "dataset_audit.csv"
    )

    print("\n[+] Audit report saved")


if __name__ == "__main__":
    audit_datasets()
