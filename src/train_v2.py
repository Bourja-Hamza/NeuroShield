
import hashlib
import json
import time

from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import ParameterGrid

from train_model import calculate_metrics, read_training_splits
from v2_features import build_features, FEATURE_SETS


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "v2"
REPORT_DIR = ROOT / "reports" / "v2"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FPR = 0.05

PARAM_GRID = {
    "feature_set": list(FEATURE_SETS),
    "n_estimators": [100, 200],
    "max_samples": [128, 256]
}


# ==========================================
# 2. Secure Dataset Loading
# ==========================================

def load_data():

    train, val = read_training_splits(DATA_DIR)

    if train.empty or val.empty:
        raise ValueError("Empty dataset")

    if not (train["label"] == 0).all():
        raise ValueError("Training contamination")

    if set(val["label"]) != {0, 1}:
        raise ValueError("Missing validation class")

    if set(train["session_id"]) & set(val["session_id"]):
        raise ValueError("Session leakage")

    return train, val


# ==========================================
# 3. Threshold Optimization
# ==========================================

def select_threshold(y, scores):

    y = np.asarray(y)
    scores = np.asarray(scores)

    positive_scores = np.sort(scores[y == 1])
    negative_scores = np.sort(scores[y == 0])

    positives = len(positive_scores)
    negatives = len(negative_scores)

    thresholds = np.append(
        np.unique(scores),
        np.nextafter(scores.max(), np.inf)
    )

    best = None

    for threshold in thresholds:

        tp = positives - np.searchsorted(
            positive_scores,
            threshold,
            side="left"
        )

        fp = negatives - np.searchsorted(
            negative_scores,
            threshold,
            side="left"
        )

        fn = positives - tp

        fpr = fp / negatives
        recall = tp / positives

        denominator = 2 * tp + fp + fn

        f1 = (
            2 * tp / denominator
            if denominator > 0
            else 0.0
        )

        if fpr > TARGET_FPR:
            continue

        candidate = {
            "threshold": float(threshold),
            "f1": float(f1),
            "recall": float(recall),
            "fpr": float(fpr)
        }

        key = (f1, recall, -fpr)

        if best is None or key > best["key"]:

            best = {
                **candidate,
                "key": key
            }

    return best["threshold"]


# ==========================================
# 4. Model Optimization
# ==========================================

def optimize(train, val):

    y_val = val["label"].to_numpy()

    configs = list(ParameterGrid(PARAM_GRID))

    records = []
    best = None

    print("Total configurations:", len(configs))

    for number, config in enumerate(configs, 1):

        feature_set = config["feature_set"]

        X_train = build_features(
            train,
            feature_set
        )

        X_val = build_features(
            val,
            feature_set
        )

        parameters = {
            "n_estimators": config["n_estimators"],
            "max_samples": config["max_samples"],
            "contamination": "auto",
            "max_features": 1.0,
            "bootstrap": False,
            "random_state": 42,
            "n_jobs": -1
        }

        model = IsolationForest(**parameters)

        start = time.perf_counter()

        model.fit(X_train)

        elapsed = time.perf_counter() - start

        scores = -model.score_samples(X_val)

        threshold = select_threshold(
            y_val,
            scores
        )

        predictions = (
            scores >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            y_val,
            predictions,
            scores
        )

        record = {
            **config,
            "threshold": threshold,
            "training_time": elapsed,
            **metrics
        }

        records.append(record)

        print(
            f"[{number:02d}/{len(configs)}] "
            f"{feature_set:20s} | "
            f"Trees={config['n_estimators']} | "
            f"Samples={config['max_samples']} | "
            f"F1={metrics['f1']:.4f} | "
            f"Recall={metrics['recall']:.4f} | "
            f"FPR={metrics['fpr']:.4f}"
        )

        key = (
            metrics["f1"],
            metrics["recall"],
            -metrics["fpr"],
            metrics["roc_auc"]
        )

        if best is None or key > best["key"]:

            best = {
                "model": model,
                "feature_set": feature_set,
                "features": list(X_train.columns),
                "parameters": parameters,
                "threshold": threshold,
                "metrics": metrics,
                "key": key
            }

    results = pd.DataFrame(records)

    results = results.sort_values(
        ["f1", "recall", "fpr"],
        ascending=[False, False, True]
    )

    results.to_csv(
        REPORT_DIR / "optimization_results.csv",
        index=False
    )

    return best, results


# ==========================================
# 5. Save NeuroShield V2
# ==========================================

def save_model(best):

    path = MODEL_DIR / "isolation_forest.joblib"

    bundle = {
        "version": "2.0",
        "model": best["model"],
        "feature_set": best["feature_set"],
        "features": best["features"],
        "parameters": best["parameters"],
        "threshold": best["threshold"]
    }

    joblib.dump(bundle, path)

    checksum = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    metadata = {
        "project": "NeuroShield",
        "version": "2.0",
        "algorithm": "Isolation Forest",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "sklearn_version": sklearn.__version__,

        "feature_set": best["feature_set"],
        "features": best["features"],
        "parameters": best["parameters"],
        "threshold": best["threshold"],
        "target_fpr": TARGET_FPR,
        "score_convention": "negative_score_samples",
        "validation_metrics": best["metrics"],
        "model_sha256": checksum
    }

    (MODEL_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    (MODEL_DIR / "model.sha256").write_text(
        f"{checksum}  {path.name}\n",
        encoding="utf-8"
    )

    print("\n[+] NeuroShield V2 saved")
    print("SHA-256:", checksum)


# ==========================================
# 6. Validation Analysis
# ==========================================

def save_validation(best, val):

    X = build_features(
        val,
        best["feature_set"]
    )

    scores = -best["model"].score_samples(X)

    predictions = (
        scores >= best["threshold"]
    ).astype(int)

    results = val.copy()

    results["anomaly_score"] = scores
    results["prediction"] = predictions

    results["correct"] = (
        results["label"] == predictions
    )

    results.to_csv(
        REPORT_DIR / "validation_predictions.csv",
        index=False
    )

    summary = results.groupby("scenario").agg(
        observations=("label", "count"),
        alerts=("prediction", "sum"),
        mean_score=("anomaly_score", "mean"),
        correctness=("correct", "mean")
    )

    summary.to_csv(
        REPORT_DIR / "scenario_validation.csv"
    )

    print("\n=== DETECTION BY SCENARIO ===")
    print(summary.round(4).to_string())


# ==========================================
# 7. Main Pipeline
# ==========================================

def main():

    print("=== NEUROSHIELD V2 OPTIMIZATION ===")

    train, val = load_data()

    print("Training samples:", len(train))
    print("Validation samples:", len(val))
    print("Target FPR:", TARGET_FPR)

    best, results = optimize(train, val)

    print("\n=== TOP 5 CONFIGURATIONS ===")

    columns = [
        "feature_set",
        "n_estimators",
        "max_samples",
        "precision",
        "recall",
        "f1",
        "fpr",
        "roc_auc"
    ]

    print(
        results[columns]
        .head(5)
        .round(4)
        .to_string(index=False)
    )

    print("\n=== BEST CONFIGURATION ===")

    print("Feature set:", best["feature_set"])
    print("Features:", best["features"])
    print("Threshold:", best["threshold"])

    print("\n=== V2 VALIDATION METRICS ===")

    for name, value in best["metrics"].items():

        if isinstance(value, float):
            print(f"{name:20s}: {value:.4f}")
        else:
            print(f"{name:20s}: {value}")

    if best["metrics"]["recall"] < 0.85:

        print(
            "\n[WARNING] Recall objective not reached"
        )

    save_model(best)
    save_validation(best, val)

    print("\n[+] Optimization completed")
    print("[+] Test dataset has not been used")


if __name__ == "__main__":
    main()
