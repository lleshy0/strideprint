import os

import numpy as np
import pandas as pd

from strideprint.config import DataConfig
from strideprint.features import extract_recording_features
from strideprint.model import Model
from strideprint.preprocessing import resample_recording

EXPECTED_COLUMNS = {"subject", "activity", "timestamp", "x", "y", "z", "sensor"}


class Gallery:
    """A gallery of biometric gait records. Used to identify to who a new recording belongs to.

    Stores each person's raw recording (accelerometer and gyroscope data) and keeps their centroid (mean embedding) in memory.
    Centroids are recomputed on load, to match the model it was loaded with.
    """

    def __init__(self, model: Model):
        self._model = model
        self._recordings: dict[int, pd.DataFrame] = {}
        self._centroids: dict[int, np.ndarray] = {}

    def __contains__(self, subject: int) -> bool:
        return subject in self._centroids

    def __len__(self) -> int:
        return len(self._centroids)

    def is_empty(self) -> bool:
        """Return True if the gallery has not been populated yet, False otherwise."""
        return True if (self._recordings == {}) & (self._centroids == {}) else False

    def enroll(self, subject: int, recording: pd.DataFrame):
        """Store the raw recording and compute the centroid."""
        self._centroids[subject] = self._embed_recording(recording).mean(axis=0)
        recording = recording.assign(subject=subject)
        self._recordings[subject] = recording

    def _embed_recording(self, recording: pd.DataFrame) -> np.ndarray:
        """Take in a raw recording, resample it and extract features.
        Does standard checks for data quality."""
        missing = EXPECTED_COLUMNS - set(recording.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        if set(recording["sensor"]) != set(DataConfig.sensors):
            raise ValueError(f"Extra or missing sensors. Expected: {DataConfig.sensors}")

        windows = extract_recording_features(resample_recording(recording))
        if windows.empty:
            raise ValueError(f"Empty recording.")

        return self._model.embed(windows)

    def distances(self, recording: pd.DataFrame) -> dict[int, float]:
        """Compute distance from the recording's mean embedding to every enrolled centroid."""
        if not self._centroids:
            raise ValueError("Gallery is empty.")
        mean = self._embed_recording(recording).mean(axis=0)
        return {subject: float(np.linalg.norm(mean - centroid)) for subject, centroid in self._centroids.items()}

    def identify(self, recording: pd.DataFrame) -> tuple[int | None, float]:
        """Give closest match and its distance. Subject is None if distance is above the max_match_distance threshold."""
        distances = self.distances(recording)
        nearest = min(distances, key=distances.get)
        return (nearest if distances[nearest] <= self._model.max_match_distance else None), distances[nearest]

    def save(self, directory: str, subject: int):
        """Save one subject's raw recording."""
        os.makedirs(directory, exist_ok=True)
        _write_recording(self._recordings[subject], os.path.join(directory, f"{subject}.parquet"))

    @classmethod
    def load(cls, directory: str, model: Model):
        """Load each saved subject. Recomputes centroids."""
        gallery = cls(model)
        if not os.path.isdir(directory) or not any(name.endswith(".parquet") for name in os.listdir(directory)):
            return gallery  # in case the gallery is empty (enrollment would crash), also handles a dir with only leftover tmp files
        for subject, recording in pd.read_parquet(directory).groupby("subject"):
            gallery.enroll(int(subject), recording)
        return gallery


def _write_recording(recording: pd.DataFrame, path: str) -> None:
    """Write a recording with a fixed schema. Atomic: writes to temp first in case of a crash."""
    directory, name = os.path.split(path)
    temporary = os.path.join(
        directory, f".{name}.tmp"
    )  # a dot prefix makes pd.read_parquet skip temp files in case they're not cleaned up properly
    recording.astype(
        {"subject": "int64", "timestamp": "int64", "x": "float64", "y": "float64", "z": "float64"}
    ).to_parquet(temporary, index=False)
    os.replace(temporary, path)


def seed(recordings: pd.DataFrame, directory: str) -> list[int]:
    """Save each subject's recording into a gallery directory.
    Skips subjects which are already written. Returns the subjects that were written."""
    os.makedirs(directory, exist_ok=True)
    written = []
    for subject, recording in recordings.groupby("subject"):
        path = os.path.join(directory, f"{subject}.parquet")
        if not os.path.exists(path):
            _write_recording(recording, path)
            written.append(int(subject))
    return written
