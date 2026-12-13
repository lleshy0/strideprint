import numpy as np
import pandas as pd

from strideprint.config import DataConfig
from strideprint.evaluate import accuracy, chunk_recording, evaluate, split_recording, train_test_split_on_subjects
from strideprint.features import extract_recording_features
from strideprint.model import Model
from strideprint.preprocessing import STEP_NS, resample_recording

SCALES = {1600: 1.0, 1601: 2.0, 1602: 3.0}
NS = 1_000_000_000  # nanoseconds per second


def _mock_raw_recording(subject: int, seed: int, seconds: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = seconds * DataConfig.sample_rate_hz
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "subject": subject,
                    "activity": "A",
                    "timestamp": np.arange(n) * STEP_NS,
                    "x": SCALES[subject] * rng.normal(size=n),
                    "y": SCALES[subject] * rng.normal(size=n),
                    "z": SCALES[subject] * rng.normal(size=n),
                    "sensor": sensor,
                }
            )
            for sensor in DataConfig.sensors
        ],
        ignore_index=True,
    )


class _BrokenClock:
    """Works like a Gallery but identify() always just returns the same subject (with distance 0)."""

    def __init__(self, subject: int):
        self.subject = subject

    def identify(self, recording: pd.DataFrame) -> tuple[int, float]:
        return self.subject, 0.0


def test_train_test_split_on_subjects():
    subjects = list(range(1600, 1610))

    train, test = train_test_split_on_subjects(subjects.copy(), 0.8)

    assert len(train) == 8 and len(test) == 2
    assert set(train) | set(test) == set(subjects)
    assert not set(train) & set(test)


def test_train_test_split_on_subjects_is_deterministic():
    first = train_test_split_on_subjects(list(range(1600, 1610)), 0.8)
    second = train_test_split_on_subjects(list(range(1600, 1610)), 0.8)

    assert first == second


def test_split_recording():
    recording = pd.DataFrame({"timestamp": np.arange(10) * NS})

    enroll, probe = split_recording(recording, 0.5)

    assert list(enroll["timestamp"]) == [t * NS for t in range(5)]
    assert list(probe["timestamp"]) == [t * NS for t in range(5, 10)]


def test_chunk_recording_drops_short_leftover():
    recording = pd.DataFrame({"timestamp": np.arange(65 * 20) * STEP_NS})  # 65 s at 20 Hz

    chunks = chunk_recording(recording, 30)

    assert len(chunks) == 2  # 0–30 s and 30–60 s; the 5 s leftover is dropped
    assert all(len(chunk) == 30 * 20 for chunk in chunks)


def test_accuracy():
    probes = [(1600, pd.DataFrame()), (1601, pd.DataFrame()), (1600, pd.DataFrame()), (1602, pd.DataFrame())]

    assert accuracy(probes, _BrokenClock(1600)) == 0.5


def test_evaluate_identifies_separable_subjects():
    features = pd.concat(
        extract_recording_features(resample_recording(_mock_raw_recording(subject, seed)))
        for subject in SCALES
        for seed in range(3)
    )
    model = Model().fit(features)
    model.max_match_distance = float("inf")
    train_recordings = _mock_raw_recording(1600, seed=100)
    test_recordings = pd.concat([_mock_raw_recording(s, seed=100, seconds=70) for s in (1601, 1602)])

    assert evaluate(model, train_recordings, test_recordings) == 1.0
