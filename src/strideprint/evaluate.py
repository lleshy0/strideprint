import random

import pandas as pd

from strideprint.config import DataConfig
from strideprint.gallery import Gallery
from strideprint.model import Model


def train_test_split_on_subjects(subjects: list, fraction_of_train_subjects: float):
    """Split the WISDM subjects into train/test."""
    random.Random(DataConfig.random_seed).shuffle(subjects)
    train_set_size = round(len(subjects) * fraction_of_train_subjects)
    train_subjects, test_subjects = subjects[:train_set_size], subjects[train_set_size:]
    return train_subjects, test_subjects


def split_recording(recording: pd.DataFrame, enroll_fraction: float):
    """Split a subject's recording into two parts along the time dimension, based on the passed proportion."""
    start, end = recording["timestamp"].min(), recording["timestamp"].max()
    cutoff = start + enroll_fraction * (end - start)
    return recording[recording["timestamp"] < cutoff], recording[recording["timestamp"] >= cutoff]


def chunk_recording(recording: pd.DataFrame, seconds_per_chunk: float):
    """Divide a recording into smaller chunks of a specified length."""
    ns_per_chunk = seconds_per_chunk * 1e9  # convert to nanoseconds
    time_elapsed = recording["timestamp"] - recording["timestamp"].min()
    chunks = [chunk for _, chunk in recording.groupby(time_elapsed // ns_per_chunk)]
    return [chunk for chunk in chunks if chunk["timestamp"].max() - chunk["timestamp"].min() >= 0.9 * ns_per_chunk]


def accuracy(probes: list[tuple[int, pd.DataFrame]], gallery: Gallery):
    """Compute the accuracy of a gallery identifying a set of probes."""
    success = 0
    for subject, chunk in probes:
        pred, _ = gallery.identify(chunk)
        if subject == pred:
            success += 1
    return float(success / len(probes))


def evaluate(model: Model, train_recordings: pd.DataFrame, test_recordings: pd.DataFrame) -> float:
    """Evaluate a model. Populates a fresh gallery with train subjects, enrolls each test subject,
    and evaluates id-accuracy for unseen test recordings."""
    gallery = Gallery(model)

    for subject, recording in train_recordings.groupby("subject"):
        gallery.enroll(subject, recording)

    SECONDS_PER_CHUNK = 30
    probes = []
    for subject, recording in test_recordings.groupby("subject"):
        enroll_part, live_part = split_recording(recording, 0.5)
        gallery.enroll(int(subject), enroll_part)
        probes += [(int(subject), chunk) for chunk in chunk_recording(live_part, SECONDS_PER_CHUNK)]

    return accuracy(probes, gallery)
