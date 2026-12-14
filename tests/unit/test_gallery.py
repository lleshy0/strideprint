import os

import numpy as np
import pandas as pd
import pytest

from strideprint.config import DataConfig
from strideprint.features import extract_recording_features
from strideprint.gallery import Gallery, seed
from strideprint.model import Model
from strideprint.preprocessing import STEP_NS, resample_recording

SCALES = {1600: 1.0, 1601: 2.0, 1602: 3.0}


def _mock_raw_recording(subject: int, seed: int, seconds: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = seconds * DataConfig.sample_rate_hz
    scale = SCALES[subject]
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "subject": subject,
                    "activity": "A",
                    "timestamp": np.arange(n) * STEP_NS,
                    "x": scale * rng.normal(size=n),
                    "y": scale * rng.normal(size=n),
                    "z": scale * rng.normal(size=n),
                    "sensor": sensor,
                }
            )
            for sensor in DataConfig.sensors
        ],
        ignore_index=True,
    )


@pytest.fixture(scope="module")
def model() -> Model:
    features = pd.concat(
        extract_recording_features(resample_recording(_mock_raw_recording(subject, seed)))
        for subject in SCALES
        for seed in range(3)
    )
    model = Model().fit(features)
    model.max_match_distance = float("inf")
    return model


@pytest.fixture
def gallery(model) -> Gallery:
    """Gallery with every subject enrolled."""
    gallery = Gallery(model)
    for subject in SCALES:
        gallery.enroll(subject, _mock_raw_recording(subject, seed=100))
    return gallery


def test_identify_finds_enrolled_subject(gallery):
    probe = _mock_raw_recording(1601, seed=200)

    subject, distance = gallery.identify(probe)

    assert subject == 1601
    assert distance == pytest.approx(min(gallery.distances(probe).values()))


def test_identify_returns_none_above_max_match_distance(gallery, model):
    probe = _mock_raw_recording(1601, seed=200)
    model.max_match_distance = 0.0

    try:
        assert gallery.identify(probe)[0] is None
    finally:
        model.max_match_distance = float("inf")


def test_distances_on_empty_gallery_raises(model):
    with pytest.raises(ValueError, match="empty"):
        Gallery(model).distances(_mock_raw_recording(1600, seed=200))


def test_missing_column_raises(gallery):
    probe = _mock_raw_recording(1600, seed=200).drop(columns="z")

    with pytest.raises(ValueError, match="Missing columns"):
        gallery.identify(probe)


def test_missing_sensor_raises(gallery):
    probe = _mock_raw_recording(1600, seed=200)
    probe = probe[probe["sensor"] == "accel"]

    with pytest.raises(ValueError, match="sensors"):
        gallery.identify(probe)


def test_too_short_recording_raises(gallery):
    probe = _mock_raw_recording(1600, seed=200, seconds=5)

    with pytest.raises(ValueError, match="Empty recording"):
        gallery.identify(probe)


def test_save_and_load_roundtrip(gallery, model, tmp_path):
    probe = _mock_raw_recording(1602, seed=200)

    for subject in SCALES:
        gallery.save(str(tmp_path), subject)
    loaded = Gallery.load(str(tmp_path), model)

    assert loaded.distances(probe) == pytest.approx(gallery.distances(probe))


def test_load_missing_directory_gives_empty_gallery(model, tmp_path):
    assert Gallery.load(str(tmp_path / "does_not_exist"), model).is_empty()


def test_seed_writes_each_subject_and_skips_existing(tmp_path):
    recordings = pd.concat([_mock_raw_recording(1600, seed=0), _mock_raw_recording(1601, seed=0)])
    (tmp_path / "1600.parquet").write_text("already enrolled")

    written = seed(recordings, str(tmp_path))

    assert written == [1601]
    assert (tmp_path / "1600.parquet").read_text() == "already enrolled"
    saved = pd.read_parquet(tmp_path / "1601.parquet")
    assert set(saved["subject"]) == {1601} and saved["x"].dtype == "float64"


def test_seeded_gallery_loads(model, tmp_path):
    seed(pd.concat(_mock_raw_recording(subject, seed=100) for subject in SCALES), str(tmp_path))

    loaded = Gallery.load(str(tmp_path), model)

    assert loaded.identify(_mock_raw_recording(1601, seed=200))[0] == 1601


def test_load_empty_directory_gives_empty_gallery(tmp_path, model):
    assert Gallery.load(str(tmp_path), model).is_empty()


def test_save_leaves_no_temporary_file(gallery, tmp_path):
    gallery.save(str(tmp_path), 1600)
    assert os.listdir(tmp_path) == ["1600.parquet"]


def test_load_ignores_half_written_files(gallery, model, tmp_path):
    gallery.save(str(tmp_path), 1600)
    (tmp_path / ".1601.parquet.tmp").write_bytes(b"interrupted write")
    assert len(Gallery.load(str(tmp_path), model)) == 1


def test_load_with_only_half_written_files_gives_empty_gallery(model, tmp_path):
    (tmp_path / ".1600.parquet.tmp").write_bytes(b"interrupted write")
    assert Gallery.load(str(tmp_path), model).is_empty()
