
import sys
import hashlib
import json

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from detector import NeuroShieldDetector
from feature_engineering import extract_features
from v2_features import build_features, FEATURE_SETS


DATA = ROOT / "data" / "processed"


# ==========================================
# TEST 1 — Model Integrity
# ==========================================

@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.integration
def test_model_integrity(version):

    directory = ROOT / "models" / version

    metadata = json.loads(
        (directory / "metadata.json").read_text()
    )

    model = directory / "isolation_forest.joblib"

    checksum = hashlib.sha256(
        model.read_bytes()
    ).hexdigest()

    assert checksum == metadata["model_sha256"]


# ==========================================
# TEST 2 — Normal Training Dataset
# ==========================================

@pytest.mark.integration
def test_training_labels():

    df = pd.read_csv(DATA / "train.csv")

    assert not df.empty
    assert (df["label"] == 0).all()


# ==========================================
# TEST 3 — Session Leakage
# ==========================================

@pytest.mark.integration
def test_session_separation():

    names = [
        "train",
        "validation",
        "test",
        "robustness_dev"
    ]

    sessions = {}

    for name in names:

        df = pd.read_csv(DATA / f"{name}.csv")

        sessions[name] = set(df["session_id"])

    for a, b in combinations(names, 2):

        assert not sessions[a] & sessions[b]


# ==========================================
# TEST 4 — Original Features
# ==========================================

@pytest.mark.integration
def test_original_features():

    df = pd.read_csv(DATA / "train.csv")

    X = extract_features(df)

    assert X.shape == (len(df), 8)
    assert np.isfinite(X.to_numpy()).all()
    assert "label" not in X.columns
    assert "scenario" not in X.columns
    assert "session_id" not in X.columns


# ==========================================
# TEST 5 — V2 Feature Engineering
# ==========================================

@pytest.mark.parametrize(
    "feature_set",
    list(FEATURE_SETS)
)
@pytest.mark.integration
def test_v2_features(feature_set):

    df = pd.read_csv(DATA / "train.csv")

    X = build_features(df, feature_set)

    assert len(X) == len(df)
    assert list(X.columns) == FEATURE_SETS[feature_set]
    assert np.isfinite(X.to_numpy()).all()


# ==========================================
# TEST 6 — Prediction Engine
# ==========================================

@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.integration
def test_prediction_engine(version):

    detector = NeuroShieldDetector(version)

    df = pd.read_csv(DATA / "validation.csv")

    results = detector.predict(df)

    assert len(results) == len(df)

    assert "anomaly_score" in results.columns
    assert "prediction" in results.columns
    assert "status" in results.columns

    assert results["prediction"].isin([0, 1]).all()

    assert np.isfinite(
        results["anomaly_score"]
    ).all()

    expected = (
        results["anomaly_score"] >= detector.threshold
    ).astype(int)

    assert np.array_equal(
        expected,
        results["prediction"]
    )


# ==========================================
# TEST 7 — Benchmark Reproducibility
# ==========================================

@pytest.mark.benchmark
def test_v2_reproducibility():

    detector = NeuroShieldDetector("v2")

    df = pd.read_csv(DATA / "test.csv")

    results = detector.predict(df)

    fp = (
        (results["label"] == 0)
        & (results["prediction"] == 1)
    ).sum()

    fn = (
        (results["label"] == 1)
        & (results["prediction"] == 0)
    ).sum()

    tp = (
        (results["label"] == 1)
        & (results["prediction"] == 1)
    ).sum()

    assert fp == 0
    assert fn == 36
    assert tp == 145
