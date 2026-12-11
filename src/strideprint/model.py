import numpy as np
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from strideprint.features import FEATURE_NAMES
import pandas as pd
import os
import joblib
import json

PIPELINE_FILE = "pipeline.joblib"
METADATA_FILE = "model.json"


class Model:
    """Embedding model using LDA to learn a projection that makes it easier to identify subjects."""

    def __init__(self):
        self._pipeline: Pipeline = make_pipeline(
            StandardScaler(), LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
        )
        self.threshold: float | None = None

    def fit(self, features: pd.DataFrame):
        """Fit the embedding model on the training subjects."""
        self._pipeline.fit(features[FEATURE_NAMES], features["subject"])
        self.threshold = None
        return self

    def embed(self, features: pd.DataFrame) -> np.ndarray:
        """Embeddings of window features, one row per window."""
        return self._pipeline.transform(features[FEATURE_NAMES])

    def save(self, directory: str) -> None:
        if self.threshold is None:
            raise ValueError("The model's threshold has not been set.")

        os.makedirs(directory, exist_ok=True)
        joblib.dump(self._pipeline, os.path.join(directory, PIPELINE_FILE))
        with open(os.path.join(directory, METADATA_FILE), "w") as file:
            json.dump({"threshold": self.threshold}, file)

    @classmethod
    def load(cls, directory: str) -> "Model":
        with open(os.path.join(directory, METADATA_FILE)) as file:
            stored = json.load(file)
        model = cls()
        model._pipeline = joblib.load(os.path.join(directory, PIPELINE_FILE))
        model.threshold = stored["threshold"]
        return model
