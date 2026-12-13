import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from strideprint.features import FEATURE_NAMES


class Model:
    """Embedding model using LDA to learn a projection that makes it easier to identify subjects.
    Holds max_match_distance, a threshold used to decide if a subject is unknown."""

    def __init__(self):
        self._pipeline: Pipeline = make_pipeline(
            StandardScaler(), LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
        )
        self.max_match_distance: float | None = None

    def fit(self, features: pd.DataFrame):
        """Fit the embedding model on the training subjects."""
        self._pipeline.fit(features[FEATURE_NAMES], features["subject"])
        self.max_match_distance = None
        return self

    def embed(self, features: pd.DataFrame) -> np.ndarray:
        """Embeddings of window features, one row per window."""
        return self._pipeline.transform(features[FEATURE_NAMES])

    def standardize(self, features: pd.DataFrame) -> np.ndarray:
        """Z-scores of window features relative to the training data via the sklearn StandardScaler."""
        return self._pipeline[0].transform(features[FEATURE_NAMES])

    def log(self, registered_name: str) -> int:
        """Upload the model to MLflow and register it."""
        if self.max_match_distance is None:
            raise ValueError("Model's max match distance not set.")
        info = mlflow.sklearn.log_model(
            self._pipeline,
            name="model",
            registered_model_name=registered_name,
            metadata={"max_match_distance": self.max_match_distance},
        )
        return info.registered_model_version

    @classmethod
    def load(cls, uri: str) -> "Model":
        """uri like 'models:/strideprint@production'"""
        model = cls()
        model._pipeline = mlflow.sklearn.load_model(uri)
        model.max_match_distance = mlflow.models.get_model_info(uri).metadata["max_match_distance"]
        return model
