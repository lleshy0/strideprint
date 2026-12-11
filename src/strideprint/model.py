import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from strideprint.features import FEATURE_NAMES

PIPELINE_FILE = "pipeline.joblib"
METADATA_FILE = "model.json"


class Model:
    """Embedding model using LDA to learn a projection that makes it easier to identify subjects.
    Holds max_match_distance, a threshold used to decide if a subjects in unknown."""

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

    def save(self, directory: str) -> None:
        if self.max_match_distance is None:
            raise ValueError("The model's max match distance has not been set.")

        os.makedirs(directory, exist_ok=True)
        joblib.dump(self._pipeline, os.path.join(directory, PIPELINE_FILE))
        with open(os.path.join(directory, METADATA_FILE), "w") as file:
            json.dump({"max_match_distance": self.max_match_distance}, file)

    @classmethod
    def load(cls, directory: str) -> "Model":
        with open(os.path.join(directory, METADATA_FILE)) as file:
            stored = json.load(file)
        model = cls()
        model._pipeline = joblib.load(os.path.join(directory, PIPELINE_FILE))
        model.max_match_distance = stored["max_match_distance"]
        return model
