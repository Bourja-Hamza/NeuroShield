
from pathlib import Path
import json

import pandas as pd

from evaluate_model import load_model, predict, evaluate
from feature_engineering import extract_features
from v2_features import build_features


ROOT = Path(__file__).resolve().parents[1]

LAB_DIR = ROOT / "reports/v1/robustness_lab"

models = {
    "v1": load_model("v1"),
    "v2": load_model("v2")
}

rows = []

for path in sorted(LAB_DIR.glob("*/metrics.json")):

    report = json.loads(path.read_text())

    predictions_path = (
        path.parent / "predictions.csv"
    )

    df = pd.read_csv(
        predictions_path
    ).reset_index(drop=True)

    for version, bundle in models.items():

        if "feature_set" in bundle:

            X = build_features(
                df,
                bundle["feature_set"]
            )

        else:

            X = extract_features(df)

        results = predict(bundle, df, X)

        metrics = evaluate(results)

        rows.append({
            "run_id": report["run_id"],
            "profile": report["profile"],
            "version": version,
            "observations": len(df),
            "recall": metrics["recall"],
            "detected": metrics["true_positives"],
            "missed": metrics["false_negatives"]
        })

if not rows:
    raise SystemExit("No robustness experiments found")

results = pd.DataFrame(rows)

print("\n=== INDIVIDUAL RESULTS ===")
print(results.round(4).to_string(index=False))

summary = results.groupby(
    ["profile", "version"]
).agg(
    runs=("run_id", "nunique"),
    recall=("recall", "mean"),
    detected=("detected", "sum"),
    missed=("missed", "sum")
)

print("\n=== ROBUSTNESS COMPARISON ===")
print(summary.round(4).to_string())

results.to_csv(
    ROOT / "reports/robustness_comparison.csv",
    index=False
)

print("\n[+] Comparison saved")
