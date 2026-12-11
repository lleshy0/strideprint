from pyspark.sql import DataFrame
from strideprint.config import DataConfig
import pandas as pd
import numpy as np

from pyspark.sql.types import StructType, StructField, IntegerType, StringType, LongType, FloatType

FEATURE_NAMES = [
    f"{sensor}_{name}"
    for sensor in DataConfig.sensors
    for name in ("x_std", "y_std", "z_std", "xy_correlation", "xz_correlation", "yz_correlation", "resultant")
]
FEATURES_SCHEMA = StructType(
    [
        StructField("subject", IntegerType()),
        StructField("activity", StringType()),
        StructField("window_start", LongType()),
    ]
    + [StructField(name, FloatType()) for name in FEATURE_NAMES]
)


def get_features(data: DataFrame) -> DataFrame:
    """Get the features of multiple subjects. This project's default features pipeline for the WISDM training data."""
    return data.groupBy("subject", "activity").applyInPandas(extract_recording_features, schema=FEATURES_SCHEMA)


def extract_recording_features(recording: pd.DataFrame) -> pd.DataFrame:
    """Cut a single recording into windows and extract features from each.
    For efficiency, builds only a single dataframe from dict entries for features at the end."""

    WINDOW_SIZE = DataConfig.window_length_seconds * DataConfig.sample_rate_hz
    STEP_SIZE = round(WINDOW_SIZE * (1 - DataConfig.window_overlap_fraction))

    recording = recording.sort_values("timestamp")
    windows = []
    for i in range(0, len(recording) - WINDOW_SIZE + 1, STEP_SIZE):
        window = recording[i : i + WINDOW_SIZE]
        windows.append(
            {
                "subject": recording["subject"].iloc[0],
                "activity": recording["activity"].iloc[0],
                "window_start": window["timestamp"].iloc[0],
                **_extract_window_features(window),
            }
        )

    return pd.DataFrame(windows)


def _extract_window_features(window: pd.DataFrame) -> dict[str, float]:
    """Extract the features from a single window."""
    features = {}
    for sensor in DataConfig.sensors:
        features |= _extract_sensor_features(window, sensor)
    return features


def _extract_sensor_features(window: pd.DataFrame, sensor: str) -> dict[str, float]:
    """Extract the features for a single sensor in the given window."""
    x = window[f"{sensor}_x"].to_numpy()
    y = window[f"{sensor}_y"].to_numpy()
    z = window[f"{sensor}_z"].to_numpy()
    magnitude = np.sqrt(x**2 + y**2 + z**2)

    return {
        f"{sensor}_x_std": _std(x),
        f"{sensor}_y_std": _std(y),
        f"{sensor}_z_std": _std(z),
        f"{sensor}_xy_correlation": _correlation(x, y),
        f"{sensor}_xz_correlation": _correlation(x, z),
        f"{sensor}_yz_correlation": _correlation(y, z),
        f"{sensor}_resultant": float(magnitude.mean()),
    }


def _std(x: np.ndarray) -> float:
    return float(np.std(x))


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])
