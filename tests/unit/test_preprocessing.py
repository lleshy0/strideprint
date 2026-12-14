from unittest import mock

import numpy as np
import pandas as pd

from strideprint.config import DataConfig, PathsConfig
from strideprint.preprocessing import (
    PREPROCESSED_SCHEMA,
    STEP_NS,
    _get_data_resampled,
    get_data_filtered,
    get_preprocessed,
    get_subjects_sampled,
    resample_recording,
)

MS = 1_000_000  # nanoseconds per millisecond


def _mock_reading(sensor: str, times_ms: list[int], subject: int = 1600, activity: str = "A") -> pd.DataFrame:
    """Raw readings made such that values are linear in time."""
    return pd.DataFrame(
        {
            "subject": subject,
            "activity": activity,
            "timestamp": [t * MS for t in times_ms],
            "x": [float(t) for t in times_ms],
            "y": [2.0 * t for t in times_ms],
            "z": 1.0,
            "sensor": sensor,
        }
    )


def _mock_recording(subject: int = 1600, activity: str = "A") -> pd.DataFrame:
    return pd.concat(
        [
            _mock_reading("accel", [0, 100, 200, 300], subject, activity),
            _mock_reading("gyro", [50, 150, 250], subject, activity),
        ],
        ignore_index=True,
    )


def test_get_data_filtered(spark):
    kept = DataConfig.activities[0]
    data = spark.createDataFrame(
        pd.concat([_mock_reading("accel", [0], activity=kept), _mock_reading("accel", [0], activity="Z")])
    )

    result = get_data_filtered(data)

    assert {row.activity for row in result.collect()} == {kept}


def test_resample_recording_covers_only_overlap():
    result = resample_recording(_mock_recording())

    np.testing.assert_array_equal(result["timestamp"], np.arange(50 * MS, 250 * MS, STEP_NS))


def test_resample_recording_interpolation():
    result = resample_recording(_mock_recording())

    expected_ms = result["timestamp"] / MS
    np.testing.assert_allclose(result["accel_x"], expected_ms)
    np.testing.assert_allclose(result["accel_y"], 2 * expected_ms)
    np.testing.assert_allclose(result["gyro_x"], expected_ms)
    np.testing.assert_allclose(result["gyro_z"], 1.0)


def test_resample_recording_does_not_depend_on_input_order():
    recording = _mock_recording()

    shuffled = recording.sample(frac=1, random_state=0)

    pd.testing.assert_frame_equal(resample_recording(shuffled), resample_recording(recording))


def test_resample_recording_returns_expected_schema():
    result = resample_recording(_mock_recording(subject=1612, activity="A"))

    assert list(result.columns) == PREPROCESSED_SCHEMA.fieldNames()
    assert (result["subject"] == 1612).all()
    assert (result["activity"] == "A").all()


def test_resample_recording_does_not_mix_subjects(spark):
    data = spark.createDataFrame(pd.concat([_mock_recording(subject=1600), _mock_recording(subject=1601)]))

    result = _get_data_resampled(data)

    assert result.schema == PREPROCESSED_SCHEMA
    counts = {row.subject: row["count"] for row in result.groupBy("subject").count().collect()}
    assert counts == {1600: 4, 1601: 4}


def test_get_preprocessed(spark, tmp_path):
    kept = DataConfig.activities[0]
    raw = pd.concat([_mock_recording(activity=kept), _mock_recording(activity="Z")])
    mock_raw_path = str(tmp_path / "raw")
    spark.createDataFrame(raw).write.parquet(mock_raw_path)
    with mock.patch.object(PathsConfig, "raw_data_path", mock_raw_path):
        result = get_preprocessed()

    assert result.schema == PREPROCESSED_SCHEMA
    assert {row.activity for row in result.select("activity").distinct().collect()} == {kept}
    assert result.count() == 4


def test_get_subjects_sampled_keeps_whole_subjects(spark):
    data = spark.createDataFrame(pd.concat([_mock_recording(subject=subject) for subject in range(1600, 1620)]))

    result = get_subjects_sampled(data, 0.5)

    counts = {row.subject: row["count"] for row in result.groupBy("subject").count().collect()}
    assert 0 < len(counts) < 20
    assert set(counts.values()) == {len(_mock_recording())}


def test_get_subjects_sampled_full_fraction_keeps_everything(spark):
    data = spark.createDataFrame(_mock_recording())

    assert get_subjects_sampled(data, 1.0) is data
