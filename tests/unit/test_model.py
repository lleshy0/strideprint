import os
from unittest import mock

import mlflow
import numpy as np
import pandas as pd
import pytest

from strideprint.features import FEATURE_NAMES
from strideprint.model import Model

SUBJECTS = [1600, 1601, 1602]


@pytest.fixture(autouse=True)
def tracking(tmp_path):
    """A mock mlflow store."""
    with mock.patch.dict(os.environ, {"MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'mlflow.db'}"}):
        mlflow.set_experiment(experiment_id=mlflow.create_experiment("test", artifact_location=tmp_path.as_uri()))
        yield


def _mock_features(windows_per_subject: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i, subject in enumerate(SUBJECTS):
        values = 10.0 * i + rng.normal(size=(windows_per_subject, len(FEATURE_NAMES)))
        rows.append(pd.DataFrame(values, columns=FEATURE_NAMES).assign(subject=subject))
    return pd.concat(rows, ignore_index=True)


def test_fit_resets_max_match_distance():
    model = Model()
    model.max_match_distance = 6.0

    model.fit(_mock_features())

    assert model.max_match_distance is None


def test_embed_gives_one_row_per_window():
    features = _mock_features()
    model = Model().fit(features)

    embeddings = model.embed(features)

    assert embeddings.shape[0] == len(features)


def test_log_without_max_match_distance_raises():
    with pytest.raises(ValueError):
        Model().fit(_mock_features()).log("test-model")


def test_log_and_load_roundtrip():
    features = _mock_features()
    model = Model().fit(features)
    model.max_match_distance = 6.0

    version = model.log("test-model")
    mlflow.MlflowClient().set_registered_model_alias("test-model", "champion", version)
    loaded = Model.load("models:/test-model@champion")

    assert loaded.max_match_distance == 6.0
    np.testing.assert_allclose(loaded.embed(features), model.embed(features))


def test_standardize_gives_zero_mean_unit_std_on_training_features():
    features = _mock_features()
    model = Model().fit(features)

    zscores = model.standardize(features)

    np.testing.assert_allclose(zscores.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(zscores.std(axis=0), 1)
