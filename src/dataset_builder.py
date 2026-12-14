
import json

from pathlib import Path

import pandas as pd

from feature_engineering import (
    clean_dataset,
    filter_intervals,
    extract_features
)


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "lab_runs"

NORMAL_SCENARIOS = [
    "idle",
    "browsing",
    "development",
    "file_activity"
]

SUSPICIOUS_SCENARIOS = [
    "file_burst",
    "network_scan"
]

MIN_RAW_SAMPLES = 100
MIN_CLEAN_SAMPLES = 60


# ==========================================
# 1. Load Laboratory Reports
# ==========================================

def load_reports():

    reports = []

    for path in sorted(REPORT_DIR.glob("*.json")):

        with path.open(encoding="utf-8") as file:
            report = json.load(file)

        if report.get("completed") is not True:
            continue

        report["start"] = pd.to_datetime(
            report["started_at"],
            utc=True
        )

        report["end"] = pd.to_datetime(
            report["ended_at"],
            utc=True
        )

        if not report["start"] < report["end"]:
            raise ValueError(
                f"Invalid report: {path.name}"
            )

        reports.append(report)

    return reports


# ==========================================
# 2. Refine Suspicious Labels
# ==========================================

def refine_labels(df, reports, used_reports):

    scenario = df["scenario"].iloc[0]

    sample_start = (
        df["timestamp"]
        - pd.to_timedelta(
            df["interval_seconds"],
            unit="s"
        )
    )

    session_start = sample_start.min()
    session_end = df["timestamp"].max()

    matches = [
        report for report in reports
        if report["scenario"] == scenario
        and report["start"] < session_end
        and report["end"] > session_start
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one matching report, "
            f"found {len(matches)}"
        )

    report = matches[0]
    run_id = report["run_id"]

    if run_id in used_reports:
        raise ValueError("Lab report already used")

    used_reports.add(run_id)

    # Exclude transition periods
    margin = pd.Timedelta(seconds=2)

    mask = (
        (sample_start >= report["start"] + margin)
        & (
            df["timestamp"]
            <= report["end"] - margin
        )
    )

    df = df.loc[mask].copy()

    df["label"] = 1

    return df


# ==========================================
# 3. Load and Clean Sessions
# ==========================================

def load_sessions():

    reports = load_reports()

    used_reports = set()

    sessions = []

    for path in sorted(RAW_DIR.glob("session_*.csv")):

        df = pd.read_csv(path)

        raw_count = len(df)

        if raw_count < MIN_RAW_SAMPLES:

            print(
                f"[SKIP] {path.name} | "
                f"Short session: {raw_count}"
            )

            continue

        df = clean_dataset(df)

        scenario = df["scenario"].iloc[0]

        if scenario in SUSPICIOUS_SCENARIOS:

            if not (df["label"] == 1).all():
                raise ValueError("Invalid suspicious label")

            df = refine_labels(
                df,
                reports,
                used_reports
            )

        elif scenario in NORMAL_SCENARIOS:

            if not (df["label"] == 0).all():
                raise ValueError("Invalid normal label")

        else:
            raise ValueError(
                f"Unknown scenario: {scenario}"
            )

        df = filter_intervals(df)

        if len(df) < MIN_CLEAN_SAMPLES:
            raise ValueError(
                f"Insufficient clean samples: "
                f"{path.name} ({len(df)})"
            )

        print(
            f"[OK] {scenario:15s} | "
            f"{raw_count} -> {len(df)} observations"
        )

        sessions.append(df)

    if not sessions:
        raise ValueError(
            "No eligible sessions in data/raw. Follow the collection instructions in README.md."
        )

    dataset = pd.concat(
        sessions,
        ignore_index=True
    )

    if dataset.duplicated(
        subset=["session_id", "timestamp"]
    ).any():
        raise ValueError("Duplicate session samples")

    return dataset


# ==========================================
# 4. Split Dataset by Sessions
# ==========================================

def split_dataset(dataset):

    assignments = {
        "train": [],
        "validation": [],
        "test": [],
        "robustness_dev": []
    }

    scenarios = (
        NORMAL_SCENARIOS
        + SUSPICIOUS_SCENARIOS
    )

    for scenario in scenarios:

        subset = dataset[
            dataset["scenario"] == scenario
        ]

        session_ids = (
            subset.groupby("session_id")["timestamp"]
            .min()
            .sort_values()
            .index
            .tolist()
        )

        if len(session_ids) < 3:

            raise ValueError(
                f"At least 3 sessions required: "
                f"{scenario}"
            )

        # Most recent session: final test
        assignments["test"].append(
            session_ids[-1]
        )

        # Previous session: validation
        assignments["validation"].append(
            session_ids[-2]
        )

        # Remaining sessions
        if scenario in NORMAL_SCENARIOS:

            assignments["train"].extend(
                session_ids[:-2]
            )

        else:

            assignments["robustness_dev"].extend(
                session_ids[:-2]
            )

    # Verify that sessions do not overlap

    all_ids = [
        session_id
        for ids in assignments.values()
        for session_id in ids
    ]

    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Session leakage detected")

    if set(all_ids) != set(dataset["session_id"]):
        raise ValueError("Unassigned sessions")

    splits = {}

    for name, ids in assignments.items():

        splits[name] = dataset[
            dataset["session_id"].isin(ids)
        ].copy()

    return splits


# ==========================================
# 5. Export Datasets
# ==========================================

def export_datasets(splits):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest = []

    print("\n=== DATASET SPLIT SUMMARY ===")

    for name, df in splits.items():

        path = PROCESSED_DIR / f"{name}.csv"

        df.to_csv(path, index=False)

        X = extract_features(df)

        normal_count = int(
            (df["label"] == 0).sum()
        )

        suspicious_count = int(
            (df["label"] == 1).sum()
        )

        print(f"\n{name.upper()}")
        print("Observations:", len(df))
        print("Sessions:", df["session_id"].nunique())
        print("Normal:", normal_count)
        print("Suspicious:", suspicious_count)
        print("Feature matrix:", X.shape)
        print("Saved:", path.name)

        for session_id, group in df.groupby("session_id"):

            manifest.append({
                "session_id": session_id,
                "scenario": group["scenario"].iloc[0],
                "split": name,
                "observations": len(group)
            })

    pd.DataFrame(manifest).to_csv(
        PROCESSED_DIR / "split_manifest.csv",
        index=False
    )


# ==========================================
# 6. Main
# ==========================================

def main():

    print("=== NEUROSHIELD DATASET BUILDER ===\n")

    dataset = load_sessions()

    splits = split_dataset(dataset)

    if not (splits["train"]["label"] == 0).all():
        raise ValueError("Training contamination")

    for name in ["validation", "test"]:

        if set(splits[name]["label"]) != {0, 1}:
            raise ValueError(
                f"Missing class in {name}"
            )

    export_datasets(splits)

    print("\n=== FINAL SUMMARY ===")
    print("Total clean observations:", len(dataset))
    print("Total sessions:", dataset["session_id"].nunique())
    print("[+] No session overlap")
    print("[+] Dataset preparation completed")


if __name__ == "__main__":
    main()
