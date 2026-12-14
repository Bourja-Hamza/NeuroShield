
import argparse
import hashlib
import json

from pathlib import Path
from v2_features import build_features

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)

from train_model import calculate_metrics
from feature_engineering import extract_features


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"


# ==========================================
# 2. Model Integrity Verification
# ==========================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(8192), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def load_model(version):

    model_dir = ROOT / "models" / version

    model_path = (
        model_dir / "isolation_forest.joblib"
    )

    metadata_path = (
        model_dir / "metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    expected = metadata["model_sha256"]

    actual = sha256_file(model_path)

    if actual != expected:
        raise RuntimeError(
            "Model integrity verification failed"
        )

    print("[OK] Model SHA-256 verified")

    # Only load trusted local artifacts
    bundle = joblib.load(model_path)

    return bundle


# ==========================================
# 3. Load Evaluation Dataset
# ==========================================

def load_dataset(split, bundle):

    path = DATA_DIR / f"{split}.csv"

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Empty dataset")

    if not df["label"].isin([0, 1]).all():
        raise ValueError("Invalid labels")

    if "feature_set" in bundle:
        X = build_features(
            df,
            bundle["feature_set"]
            )
    else:
        X = extract_features(df)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid feature values")

    return df, X


# ==========================================
# 4. Inference Engine
# ==========================================

def predict(bundle, df, X):

    model = bundle["model"]

    threshold = float(bundle["threshold"])

    if list(X.columns) != bundle["features"]:
        raise ValueError("Feature mismatch")

    if not np.isfinite(threshold):
        raise ValueError("Invalid threshold")

    scores = -model.score_samples(X)

    predictions = (
        scores >= threshold
    ).astype(int)

    results = df.copy()

    results["anomaly_score"] = scores
    results["prediction"] = predictions

    results["correct"] = (
        results["label"] == predictions
    )

    return results


# ==========================================
# 5. Scenario Analysis
# ==========================================

def analyze_scenarios(results, output_dir):

    summary = results.groupby("scenario").agg(
        observations=("label", "count"),
        real_suspicious=("label", "sum"),
        alerts=("prediction", "sum"),
        mean_score=("anomaly_score", "mean"),
        min_score=("anomaly_score", "min"),
        max_score=("anomaly_score", "max"),
        accuracy=("correct", "mean")
    )

    summary["alert_rate"] = (
        summary["alerts"]
        / summary["observations"]
    )

    print("\n=== SCENARIO ANALYSIS ===")

    print(summary.round(4).to_string())

    summary.to_csv(
        output_dir / "scenario_analysis.csv"
    )

    return summary


# ==========================================
# 6. Evaluation Metrics
# ==========================================

def evaluate(results):

    y_true = results["label"]

    predictions = results["prediction"]

    scores = results["anomaly_score"]

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    if y_true.nunique() == 2:

        return calculate_metrics(
            y_true,
            predictions,
            scores
        )

    # Single-class dataset:
    # Avoid misleading metrics

    return {
        "observations": len(results),

        "recall": (
            float(tp / (tp + fn))
            if tp + fn > 0
            else None
        ),

        "fpr": (
            float(fp / (fp + tn))
            if fp + tn > 0
            else None
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


# ==========================================
# 7. Evaluation Charts
# ==========================================

def create_charts(results, bundle, output_dir):

    y_true = results["label"]

    predictions = results["prediction"]

    scores = results["anomaly_score"]

    threshold = bundle["threshold"]

    # --------------------------------------
    # Confusion Matrix
    # --------------------------------------

    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=[0, 1],
        display_labels=["Normal", "Suspicious"],
        cmap="Blues",
        ax=ax
    )

    ax.set_title("NeuroShield - Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=180
    )

    plt.close(fig)

    # --------------------------------------
    # Score Distribution
    # --------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    bins = np.histogram_bin_edges(
        scores,
        bins=30
    )

    for label, name in [
        (0, "Normal"),
        (1, "Suspicious")
    ]:

        subset = scores[y_true == label]

        if len(subset) == 0:
            continue

        ax.hist(
            subset,
            bins=bins,
            alpha=0.55,
            density=True,
            label=name
        )

    ax.axvline(
        threshold,
        color="red",
        linestyle="--",
        label=f"Threshold: {threshold:.4f}"
    )

    ax.set_xlabel("Anomaly score")

    ax.set_ylabel("Density")

    ax.set_title("Anomaly Score Distribution")

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "score_distribution.png",
        dpi=180
    )

    plt.close(fig)

    # ROC and PR require both classes

    if y_true.nunique() < 2:

        print(
            "[INFO] ROC and PR skipped: "
            "single-class dataset"
        )

        return

    # --------------------------------------
    # ROC Curve
    # --------------------------------------

    fpr, tpr, _ = roc_curve(
        y_true,
        scores
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        fpr,
        tpr,
        label="Isolation Forest"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title("ROC Curve")

    ax.legend()

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "roc_curve.png",
        dpi=180
    )

    plt.close(fig)

    # --------------------------------------
    # Precision-Recall Curve
    # --------------------------------------

    precision, recall, _ = (
        precision_recall_curve(
            y_true,
            scores
        )
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        recall,
        precision,
        label="Isolation Forest"
    )

    ax.axhline(
        y_true.mean(),
        linestyle="--",
        label="Positive class prevalence"
    )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_title("Precision-Recall Curve")

    ax.legend()

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "precision_recall.png",
        dpi=180
    )

    plt.close(fig)


# ==========================================
# 8. Main Pipeline
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="NeuroShield Evaluation Engine"
    )

    parser.add_argument(
        "--version",
        choices=["v1", "v2"],
        default="v1"
    )

    parser.add_argument(
        "--split",
        choices=[
            "validation",
            "robustness_dev",
            "test"
        ],
        default="validation"
    )

    args = parser.parse_args()

    output_dir = (
        ROOT / "reports"
        / args.version
        / args.split
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=== NEUROSHIELD EVALUATION ===")

    print("Model:", args.version)

    print("Dataset:", args.split)

    bundle = load_model(args.version)

    df, X = load_dataset(args.split, bundle)

    print("Observations:", len(df))
    print("Sessions:", df["session_id"].nunique())
    print("Threshold:", bundle["threshold"])

    results = predict(bundle, df, X)

    metrics = evaluate(results)

    print("\n=== EVALUATION METRICS ===")

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name:20s}: {value:.4f}")
        else:
            print(f"{name:20s}: {value}")

    analyze_scenarios(
        results,
        output_dir
    )

    create_charts(
        results,
        bundle,
        output_dir
    )

    results.to_csv(
        output_dir / "predictions.csv",
        index=False
    )

    report = {
        "version": args.version,
        "dataset": args.split,
        "threshold": bundle["threshold"],
        "observations": len(results),
        "metrics": metrics
    }

    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n[+] Evaluation completed")
    print("[+] Reports:", output_dir)


if __name__ == "__main__":
    main()
