import numpy as np
import pandas as pd
import pytest

from strideprint.config import DataConfig
from strideprint.features import (
    FEATURE_NAMES,
    FEATURIZED_SCHEMA,
    _correlation,
    _extract_sensor_features,
    _extract_window_features,
    _std,
    extract_recording_features,
    get_features,
)
from strideprint.preprocessing import STEP_NS

WINDOW_SIZE = DataConfig.window_length_seconds * DataConfig.sample_rate_hz

EXPECTED = {
    "x_std": 1.0,
    "y_std": 2.0,
    "z_std": 1.0,
    "xy_correlation": 1.0,
    "xz_correlation": -1.0,
    "yz_correlation": -1.0,
    "resultant": np.sqrt(6),
}


def _mock_recording(n_samples: int = 600, subject: int = 1600) -> pd.DataFrame:
    x = np.resize([1.0, -1.0], n_samples)
    recording = pd.DataFrame({"subject": subject, "activity": "A", "timestamp": np.arange(n_samples) * STEP_NS})
    for sensor in DataConfig.sensors:
        recording[f"{sensor}_x"] = x
        recording[f"{sensor}_y"] = 2 * x
        recording[f"{sensor}_z"] = -x
    return recording


def test_std():
    assert _std(np.array([1.0, -1.0, 1.0, -1.0])) == 1.0


def test_correlation():
    a = np.array([1.0, 2.0, 3.0, 4.0])

    assert np.isclose(_correlation(a, 2 * a + 1), 1.0)
    assert np.isclose(_correlation(a, -a), -1.0)


def test_extract_sensor_features():
    result = _extract_sensor_features(_mock_recording(WINDOW_SIZE), "accel")

    assert result == pytest.approx({f"accel_{name}": value for name, value in EXPECTED.items()})


def test_extract_window_features_has_all_feature_names():
    result = _extract_window_features(_mock_recording(WINDOW_SIZE))

    assert list(result) == FEATURE_NAMES


def test_extract_recording_features():
    recording = _mock_recording(600)
    shuffled = recording.sample(frac=1, random_state=0)

    result = extract_recording_features(shuffled)

    assert len(result) == 5
    assert (result["subject"] == 1600).all() and (result["activity"] == "A").all()
    assert list(result["window_start"]) == [i * STEP_NS for i in (0, 100, 200, 300, 400)]
    for sensor in DataConfig.sensors:
        for name, value in EXPECTED.items():
            np.testing.assert_allclose(result[f"{sensor}_{name}"], value)


def test_extract_recording_features_too_short_gives_no_windows():
    assert extract_recording_features(_mock_recording(WINDOW_SIZE - 1)).empty


def test_get_features(spark):
    data = spark.createDataFrame(pd.concat([_mock_recording(subject=1600), _mock_recording(subject=1601)]))

    result = get_features(data)

    assert result.schema == FEATURIZED_SCHEMA
    counts = {row.subject: row["count"] for row in result.groupBy("subject").count().collect()}
    assert counts == {1600: 5, 1601: 5}
