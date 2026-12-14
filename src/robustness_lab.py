
import argparse
import json
import subprocess
import sys
import time
import uuid
import tempfile

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from evaluate_model import load_model, predict, evaluate

from feature_engineering import (
    clean_dataset,
    filter_intervals,
    extract_features
)


ROOT = Path(__file__).resolve().parents[1]

WORKSPACE = ROOT / "lab" / "workspace"
DATA_DIR = ROOT / "data" / "robustness"
REPORT_DIR = ROOT / "reports" / "v1" / "robustness_lab"


def utc_now():
    return datetime.now(timezone.utc)


# ==========================================
# 1. Controlled File Workload
# ==========================================

def generate_workload(directory, rate, duration=90):

    counter = 0
    started_at = utc_now()

    for second in range(duration):

        tick = time.monotonic()

        for _ in range(rate):

            counter += 1

            path = directory / f"sample_{counter}.txt"

            path.write_text(
                "NeuroShield test data\n" * 50,
                encoding="utf-8"
            )

        print(
            f"[LAB] Second {second + 1}/{duration}"
            f" | Files created: {counter}"
        )

        elapsed = time.monotonic() - tick

        time.sleep(max(0, 1 - elapsed))

    return started_at, utc_now(), counter


# ==========================================
# 2. Launch Isolated Collection
# ==========================================

def run_experiment(profile):

    rates = {
        "reference": 10,
        "moderate": 3
    }

    rate = rates[profile]

    run_id = uuid.uuid4().hex[:12]

    run_dir = DATA_DIR / run_id
    output_dir = REPORT_DIR / run_id

    run_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True)
    WORKSPACE.mkdir(parents=True, exist_ok=True)

    bundle = load_model("v1")

    collector_code = """
import sys
from pathlib import Path
from src import behavior_collector as bc

bc.DATA_DIR = Path(sys.argv[1])

bc.collect(
    duration=110,
    interval=1.0,
    scenario="file_burst",
    label=1
)
"""

    process = subprocess.Popen(
    [
        sys.executable,
        "-c",
        collector_code,
        str(run_dir)
    ],
    cwd=ROOT,
    shell=False
)

    try:

        time.sleep(5)

        if process.poll() is not None:
            raise RuntimeError("Collector failed")

        with tempfile.TemporaryDirectory(
            prefix="robustness_",
            dir=WORKSPACE
        ) as temp:

            start, end, count = generate_workload(
                Path(temp),
                rate
            )

            return_code = process.wait(timeout=60)

            if return_code != 0:
                raise RuntimeError("Collection failed")

    finally:

        if process.poll() is None:

            process.terminate()

            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    # ======================================
    # 3. Load and Refine Observations
    # ======================================

    files = list(run_dir.glob("session_*.csv"))

    if len(files) != 1:
        raise RuntimeError("Unexpected CSV count")

    df = clean_dataset(
        pd.read_csv(files[0])
    )

    sample_start = (
        df["timestamp"]
        - pd.to_timedelta(
            df["interval_seconds"],
            unit="s"
        )
    )

    margin = pd.Timedelta(seconds=2)

    mask = (
        (sample_start >= start + margin)
        & (df["timestamp"] <= end - margin)
    )

    df = filter_intervals(
        df.loc[mask].copy()
    )

    if len(df) < 60:
        raise RuntimeError("Insufficient samples")

    # ======================================
    # 4. Evaluate Frozen Model V1
    # ======================================

    X = extract_features(df)

    results = predict(bundle, df, X)

    metrics = evaluate(results)

    # ======================================
    # 5. Export Results
    # ======================================

    report = {
        "run_id": run_id,
        "profile": profile,
        "model_version": "1.0",
        "threshold": bundle["threshold"],
        "started_at": start.isoformat(),
        "ended_at": end.isoformat(),
        "files_created": count,
        "observations": len(results),
        "metrics": metrics
    }

    results.to_csv(
        output_dir / "predictions.csv",
        index=False
    )

    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n=== ROBUSTNESS EXPERIMENT ===")
    print("Profile:", profile)
    print("Files created:", count)
    print("Observations:", len(results))
    print("Recall:", round(metrics["recall"], 4))
    print("Detected:", metrics["true_positives"])
    print("Missed:", metrics["false_negatives"])
    print("Report:", output_dir)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profile",
        choices=["reference", "moderate"],
        required=True
    )

    args = parser.parse_args()

    run_experiment(args.profile)


if __name__ == "__main__":
    main()
