import numpy as np
import pandas as pd
import pytest

from strideprint.features import FEATURE_NAMES
from strideprint.model import Model

SUBJECTS = [1600, 1601, 1602]


def _mock_features(windows_per_subject: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i, subject in enumerate(SUBJECTS):
        values = 10.0 * i + rng.normal(size=(windows_per_subject, len(FEATURE_NAMES)))
        rows.append(pd.DataFrame(values, columns=FEATURE_NAMES).assign(subject=subject))
    return pd.concat(rows, ignore_index=True)


def test_fit_resets_threshold():
    model = Model()
    model.threshold = 6.0

    model.fit(_mock_features())

    assert model.threshold is None


def test_embed_gives_one_row_per_window():
    features = _mock_features()
    model = Model().fit(features)

    embeddings = model.embed(features)

    assert embeddings.shape == (len(features), len(SUBJECTS) - 1)  # LDA gives at most n_classes - 1 dimensions


def test_predict_separates_subjects():
    features = _mock_features()
    model = Model().fit(features)

    assert (model.predict(features) == features["subject"]).all()


def test_save_without_threshold_raises(tmp_path):
    model = Model().fit(_mock_features())

    with pytest.raises(ValueError):
        model.save(str(tmp_path))


def test_save_and_load_roundtrip(tmp_path):
    features = _mock_features()
    model = Model().fit(features)
    model.threshold = 6.0

    model.save(str(tmp_path))
    loaded = Model.load(str(tmp_path))

    assert loaded.threshold == 6.0
    np.testing.assert_allclose(loaded.embed(features), model.embed(features))
