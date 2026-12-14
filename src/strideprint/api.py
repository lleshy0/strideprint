from contextlib import asynccontextmanager

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from prometheus_client import Counter, Gauge, Histogram, Info
from prometheus_fastapi_instrumentator import Instrumentator

from strideprint.config import ModelConfig, PathsConfig
from strideprint.features import FEATURE_NAMES, extract_recording_features
from strideprint.gallery import Gallery
from strideprint.model import Model
from strideprint.preprocessing import resample_recording
from strideprint.utils import read_phyphox

IDENTIFY_RESULTS = Counter("strideprint_identify_results", "Identify outcomes", labelnames=["result"])
IDENTIFY_DISTANCE = Histogram(
    "strideprint_identify_distance",
    "Distance from a probe to its nearest centroid",
    buckets=(0.5, 1, 2, 3, 4, 5, 6, 8, 12),
)
IDENTIFY_SECONDS = Histogram(
    "strideprint_identify_seconds",
    "Time to identify a probe",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)
REJECTED_RECORDINGS = Counter("strideprint_rejected_recordings", "Bad uploads", labelnames=["endpoint", "reason"])
RECORDING_SECONDS = Histogram(
    "strideprint_recording_seconds",
    "Length of uploaded recordings",
    labelnames=["endpoint"],
    buckets=(10, 15, 20, 30, 45, 60, 90, 120, 300),
)
ENROLLMENTS = Counter("strideprint_enrollments", "Successful enrollments")
GALLERY_SUBJECTS = Gauge("strideprint_gallery_subjects", "Number of enrolled subjects")
MODEL = Info("strideprint_model", "Model version")
FEATURE_ZSCORE = Histogram(
    "strideprint_feature_zscore",
    "Live features standardized with the training mean and std",
    labelnames=["feature"],
    buckets=(-4, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 4),
)

for result in ("known", "unknown"):
    IDENTIFY_RESULTS.labels(result=result)
for endpoint in ("enroll", "identify"):
    RECORDING_SECONDS.labels(endpoint=endpoint)
    for reason in ("malformed_csv", "unusable_recording"):
        REJECTED_RECORDINGS.labels(endpoint=endpoint, reason=reason)
for name in FEATURE_NAMES:
    FEATURE_ZSCORE.labels(feature=name)

gallery: Gallery | None = None
model: Model | None = None


# using the lifespan functionality which executes this method when the app starts.
# this way whatever imports api.py, like the unit tests, doesn't doesn't need a trained model and gallery in the right dir to run.
@asynccontextmanager
async def lifespan(app: FastAPI):
    global gallery, model
    model = Model.load(f"models:/{ModelConfig.registered_name}@{ModelConfig.alias}")
    gallery = Gallery.load(PathsConfig.gallery_path, model)
    version = mlflow.MlflowClient().get_model_version_by_alias(ModelConfig.registered_name, ModelConfig.alias).version
    MODEL.info({"version": str(version), "alias": ModelConfig.alias})
    GALLERY_SUBJECTS.set(len(gallery))
    yield


app = FastAPI(lifespan=lifespan)
Instrumentator(
    excluded_handlers=["/health", "/metrics", "/docs.*", "/openapi.json", "/redoc"],
    should_ignore_untemplated=True,
).instrument(app).expose(app)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _to_recording(endpoint: str, accelerometer: UploadFile, gyroscope: UploadFile) -> pd.DataFrame:
    """Parse the uploaded files into one recording. Rejects malformed CSVs."""
    try:
        recording = pd.concat(
            [read_phyphox(accelerometer.file, "accel"), read_phyphox(gyroscope.file, "gyro")], ignore_index=True
        )
    except ValueError as error:
        REJECTED_RECORDINGS.labels(endpoint=endpoint, reason="malformed_csv").inc()
        raise HTTPException(status_code=400, detail=str(error))
    seconds = (recording["timestamp"].max() - recording["timestamp"].min()) / 1e9  # length in seconds
    RECORDING_SECONDS.labels(endpoint=endpoint).observe(seconds)
    return recording


def _observe_feature_drift(recording: pd.DataFrame) -> None:
    """Record each window's z-score per feature, relative to the training data the model's scaler was fit on."""
    windows = extract_recording_features(resample_recording(recording))
    if windows.empty:
        return
    zscores = model.standardize(windows)
    for column, name in enumerate(FEATURE_NAMES):
        for z in zscores[:, column]:
            if np.isfinite(z):
                FEATURE_ZSCORE.labels(feature=name).observe(z)


@app.post("/enroll/{subject}")
def enroll(subject: int, accelerometer: UploadFile, gyroscope: UploadFile) -> dict:
    if subject in gallery:
        raise HTTPException(status_code=400, detail=f"Subject {subject} already enrolled.")
    recording = _to_recording("enroll", accelerometer, gyroscope)
    try:
        gallery.enroll(subject, recording)
    except ValueError as error:
        REJECTED_RECORDINGS.labels(endpoint="enroll", reason="unusable_recording").inc()
        raise HTTPException(status_code=400, detail=str(error))
    gallery.save(PathsConfig.gallery_path, subject)
    ENROLLMENTS.inc()
    GALLERY_SUBJECTS.set(len(gallery))
    return {"enrolled": subject}


@app.post("/identify")
def identify(accelerometer: UploadFile, gyroscope: UploadFile) -> dict:
    recording = _to_recording("identify", accelerometer, gyroscope)
    try:
        with IDENTIFY_SECONDS.time():
            subject, distance = gallery.identify(recording)
    except ValueError as error:
        REJECTED_RECORDINGS.labels(endpoint="identify", reason="unusable_recording").inc()
        raise HTTPException(status_code=400, detail=str(error))
    IDENTIFY_DISTANCE.observe(distance)
    _observe_feature_drift(recording)
    IDENTIFY_RESULTS.labels(result="unknown" if subject is None else "known").inc()
    return {"subject": subject}
