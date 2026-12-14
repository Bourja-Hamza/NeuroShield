from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from behavior_collector import FEATURES
from feature_engineering import extract_features
from v2_features import FEATURE_SETS, build_features


@pytest.fixture
def synthetic_features():
    rows = pd.DataFrame({feature: [1.0, 3.0, 2.0, 6.0] for feature in FEATURES})
    return rows.assign(
        label=0,
        scenario="idle",
        session_id=["session-a", "session-a", "session-b", "session-b"],
        timestamp=pd.date_range("2026-01-01", periods=len(rows), freq="s", tz="UTC")
    )


def test_original_features(synthetic_features):
    matrix = extract_features(synthetic_features)

    assert list(matrix.columns) == list(FEATURES)
    assert matrix.shape == (4, 8)
    assert np.isfinite(matrix.to_numpy()).all()


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_v2_features(synthetic_features, feature_set):
    matrix = build_features(synthetic_features, feature_set)

    assert list(matrix.columns) == FEATURE_SETS[feature_set]
    assert len(matrix) == len(synthetic_features)
    assert np.isfinite(matrix.to_numpy()).all()


def test_temporal_features_restart_at_session_boundary(synthetic_features):
    matrix = build_features(synthetic_features, "behavior_temporal")

    assert matrix["files_mean_10s"].tolist() == [1.0, 2.0, 2.0, 4.0]
    assert matrix["connections_max_10s"].tolist() == [1.0, 3.0, 2.0, 6.0]
