
import argparse
import json

from pathlib import Path

import pandas as pd

from evaluate_model import load_model
from feature_engineering import extract_features
from v2_features import build_features


ROOT = Path(__file__).resolve().parents[1]

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


class NeuroShieldDetector:

    def __init__(self, version="v2"):

        self.version = version
        try:
            self.bundle = load_model(version)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Missing {version.upper()} model or metadata in models/{version}. "
                "Follow the training instructions in README.md."
            ) from error

        self.model = self.bundle["model"]
        self.threshold = float(self.bundle["threshold"])

    def predict(self, df):

        df = df.copy().reset_index(drop=True)

        if "feature_set" in self.bundle:

            X = build_features(
                df,
                self.bundle["feature_set"]
            )

        else:
            X = extract_features(df)

        if list(X.columns) != list(self.bundle["features"]):
            raise ValueError("Feature mismatch")

        scores = -self.model.score_samples(X)

        result = df.copy()

        result["anomaly_score"] = scores

        result["prediction"] = (
            scores >= self.threshold
        ).astype(int)

        result["status"] = result["prediction"].map({
            0: "NORMAL",
            1: "ANOMALY"
        })

        return result

    def predict_latest(self, df):

        result = self.predict(df)

        return result.iloc[-1].to_dict()

    def log_event(self, event):

        path = LOG_DIR / "security_events.jsonl"

        with path.open("a", encoding="utf-8") as file:

            file.write(
                json.dumps(event, default=str) + "\n"
            )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=["v1", "v2"],
        default="v2"
    )

    parser.add_argument(
        "--input",
        required=True
    )

    args = parser.parse_args()

    df = pd.read_csv(args.input)

    detector = NeuroShieldDetector(args.version)

    results = detector.predict(df)

    print("=== NEUROSHIELD DETECTION ENGINE ===")

    print("Model:", args.version)
    print("Threshold:", detector.threshold)
    print("Observations:", len(results))

    print(
        results["status"].value_counts()
    )

    output = LOG_DIR / "detection_results.csv"

    results.to_csv(output, index=False)

    print("[+] Results saved:", output)


if __name__ == "__main__":
    main()
