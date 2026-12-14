
import numpy as np
import pandas as pd

from behavior_collector import FEATURES


BEHAVIOR_FEATURES = [
    "files_per_second",
    "connections"
]

TEMPORAL_FEATURES = [
    "files_mean_10s",
    "files_max_10s",
    "connections_mean_10s",
    "connections_max_10s"
]

FEATURE_SETS = {
    "all_instant": list(FEATURES),

    "behavior_instant": BEHAVIOR_FEATURES,

    "behavior_temporal": (
        BEHAVIOR_FEATURES + TEMPORAL_FEATURES
    ),

    "all_temporal": (
        list(FEATURES) + TEMPORAL_FEATURES
    )
}


def build_features(df, feature_set):

    if feature_set not in FEATURE_SETS:
        raise ValueError("Unknown feature set")

    work = df.copy().reset_index(drop=True)

    work["timestamp"] = pd.to_datetime(
        work["timestamp"],
        utc=True,
        errors="raise"
    )

    X = work[FEATURES].astype(float).copy()

    selected = FEATURE_SETS[feature_set]

    if any(f in selected for f in TEMPORAL_FEATURES):

        for feature in TEMPORAL_FEATURES:
            X[feature] = 0.0

        # Never mix independent sessions
        for _, group in work.groupby("session_id"):

            group = group.sort_values("timestamp")

            if group["timestamp"].duplicated().any():
                raise ValueError("Duplicate timestamps")

            timed = group.set_index("timestamp")

            files = timed["files_per_second"].rolling(
                "10s",
                min_periods=1
            )

            connections = timed["connections"].rolling(
                "10s",
                min_periods=1
            )

            X.loc[group.index, "files_mean_10s"] = (
                files.mean().to_numpy()
            )

            X.loc[group.index, "files_max_10s"] = (
                files.max().to_numpy()
            )

            X.loc[group.index, "connections_mean_10s"] = (
                connections.mean().to_numpy()
            )

            X.loc[group.index, "connections_max_10s"] = (
                connections.max().to_numpy()
            )

    X = X[selected].astype(float)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid features")

    return X
