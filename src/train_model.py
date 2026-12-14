
import json
import time
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import IsolationForest

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score
)

from feature_engineering import (
    extract_features,
    extract_labels
)

from behavior_collector import FEATURES


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "v1"
REPORT_DIR = ROOT / "reports" / "v1"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

PARAMETERS = {
    "n_estimators": 100,
    "max_samples": 256,
    "contamination": "auto",
    "max_features": 1.0,
    "bootstrap": False,
    "random_state": 42,
    "n_jobs": -1
}


# ==========================================
# 2. Load Training and Validation Data
# ==========================================

def read_training_splits(data_dir):
    paths = [data_dir / "train.csv", data_dir / "validation.csv"]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing processed splits in {data_dir}: {', '.join(missing)}. "
            "Collect fresh sessions and run python src/dataset_builder.py."
        )
    return pd.read_csv(paths[0]), pd.read_csv(paths[1])


def load_data():

    train_df, val_df = read_training_splits(DATA_DIR)

    if train_df.empty or val_df.empty:
        raise ValueError("Empty dataset")

    if not (train_df["label"] == 0).all():
        raise ValueError("Training contamination")

    if set(val_df["label"]) != {0, 1}:
        raise ValueError("Missing validation class")

    overlap = (
        set(train_df["session_id"])
        & set(val_df["session_id"])
    )

    if overlap:
        raise ValueError("Session leakage detected")

    X_train = extract_features(train_df)
    X_val = extract_features(val_df)
    y_val = extract_labels(val_df)

    for X in [X_train, X_val]:

        if not np.isfinite(X.to_numpy()).all():
            raise ValueError("Invalid feature values")

    return X_train, X_val, y_val, val_df


# ==========================================
# 3. Train Isolation Forest
# ==========================================

def train_model(X_train):

    print("\n=== MODEL TRAINING ===")

    model = IsolationForest(**PARAMETERS)

    start = time.perf_counter()

    model.fit(X_train)

    elapsed = time.perf_counter() - start

    print("[+] Isolation Forest trained")
    print("Training samples:", len(X_train))
    print("Features:", X_train.shape[1])
    print("Number of trees:", len(model.estimators_))
    print("Samples per tree:", model.max_samples_)
    print(f"Training time: {elapsed:.4f} seconds")

    return model, elapsed


# ==========================================
# 4. Threshold Calibration
# ==========================================

def calibrate_threshold(y_true, scores):

    precision, recall, thresholds = (
        precision_recall_curve(y_true, scores)
    )

    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall

    f1_values = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0
    )

    best_index = int(np.argmax(f1_values))

    threshold = float(thresholds[best_index])

    print("\n=== THRESHOLD CALIBRATION ===")

    print(f"Best threshold: {threshold:.6f}")
    print(f"Validation F1: {f1_values[best_index]:.4f}")

    return threshold


# ==========================================
# 5. Calculate Metrics
# ==========================================

def calculate_metrics(y_true, predictions, scores):

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "precision": float(
            precision_score(
                y_true, predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true, predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true, predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),

        "average_precision": float(
            average_precision_score(y_true, scores)
        ),

        "fpr": float(fp / (fp + tn)),
        "fnr": float(fn / (fn + tp)),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


# ==========================================
# 6. Print Metrics
# ==========================================

def print_metrics(title, metrics):

    print(f"\n=== {title} ===")

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name:20s}: {value:.4f}")
        else:
            print(f"{name:20s}: {value}")


# ==========================================
# 7. File Integrity
# ==========================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(8192), b""
        ):
            digest.update(block)

    return digest.hexdigest()


# ==========================================
# 8. Save Model
# ==========================================

def save_model(model, threshold, metrics, elapsed):

    model_path = MODEL_DIR / "isolation_forest.joblib"

    bundle = {
        "version": "1.0",
        "model": model,
        "threshold": threshold,
        "features": FEATURES,
        "parameters": PARAMETERS
    }

    joblib.dump(bundle, model_path)

    checksum = sha256_file(model_path)

    metadata = {
        "project": "NeuroShield",
        "version": "1.0",
        "algorithm": "Isolation Forest",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "parameters": PARAMETERS,
        "threshold": threshold,
        "score_convention": "negative_score_samples",
        "training_time_seconds": elapsed,
        "validation_metrics": metrics,
        "model_sha256": checksum
    }

    metadata_path = MODEL_DIR / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    checksum_path = MODEL_DIR / "model.sha256"

    checksum_path.write_text(
        f"{checksum}  {model_path.name}\n",
        encoding="utf-8"
    )

    print("\n=== MODEL SAVED ===")

    print("Model:", model_path)
    print("Metadata:", metadata_path)
    print("SHA-256:", checksum)


# ==========================================
# 9. Main Pipeline
# ==========================================

def main():

    print("=== NEUROSHIELD V1 TRAINING ===")

    X_train, X_val, y_val, val_df = load_data()

    print("\nTraining shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    model, elapsed = train_model(X_train)

    # Higher score = more anomalous
    scores = -model.score_samples(X_val)

    # Initial automatic threshold
    baseline_predictions = (
        model.predict(X_val) == -1
    ).astype(int)

    baseline_metrics = calculate_metrics(
        y_val,
        baseline_predictions,
        scores
    )

    print_metrics(
        "DEFAULT MODEL VALIDATION",
        baseline_metrics
    )

    # Calibrate using validation data only
    threshold = calibrate_threshold(
        y_val,
        scores
    )

    predictions = (
        scores >= threshold
    ).astype(int)

    calibrated_metrics = calculate_metrics(
        y_val,
        predictions,
        scores
    )

    print_metrics(
        "CALIBRATED MODEL VALIDATION",
        calibrated_metrics
    )

    # Save predictions
    results = val_df.copy()

    results["anomaly_score"] = scores

    results["baseline_prediction"] = (
        baseline_predictions
    )

    results["prediction"] = predictions

    results["correct"] = (
        results["label"] == results["prediction"]
    )

    results.to_csv(
        REPORT_DIR / "validation_predictions.csv",
        index=False
    )

    # Save comparison
    comparison = pd.DataFrame([
        {
            "configuration": "default",
            **baseline_metrics
        },
        {
            "configuration": "calibrated",
            **calibrated_metrics
        }
    ])

    comparison.to_csv(
        REPORT_DIR / "validation_metrics.csv",
        index=False
    )

    # Analyze each scenario
    print("\n=== DETECTION BY SCENARIO ===")

    summary = results.groupby("scenario").agg(
        observations=("label", "count"),
        alerts=("prediction", "sum"),
        mean_score=("anomaly_score", "mean"),
        correctness=("correct", "mean")
    )

    print(summary.round(4).to_string())

    summary.to_csv(
        REPORT_DIR / "scenario_validation.csv"
    )

    save_model(
        model,
        threshold,
        calibrated_metrics,
        elapsed
    )

    print("\n[+] NeuroShield V1 training completed")
    print("[+] Test dataset has not been used")


if __name__ == "__main__":
    main()
