from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile

from strideprint.config import ModelConfig, PathsConfig
from strideprint.gallery import Gallery
from strideprint.model import Model
from strideprint.utils import read_phyphox

gallery: Gallery | None = None  # loaded using the fastapi lifespan


# using the lifespan functionality which executes this method when the app starts.
# this way whatever imports api.py, like the unit tests, doesn't doesn't need a trained model and gallery in the right dir to run.
@asynccontextmanager
async def lifespan(app: FastAPI):
    global gallery
    model = Model.load(f"models:/{ModelConfig.registered_name}@{ModelConfig.alias}")
    gallery = Gallery.load(PathsConfig.gallery_path, model)
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _to_recording(accelerometer: UploadFile, gyroscope: UploadFile) -> pd.DataFrame:
    return pd.concat(
        [read_phyphox(accelerometer.file, "accel"), read_phyphox(gyroscope.file, "gyro")], ignore_index=True
    )


@app.post("/enroll/{subject}")
def enroll(subject: int, accelerometer: UploadFile, gyroscope: UploadFile) -> dict:
    if subject in gallery:
        raise HTTPException(status_code=400, detail=f"Subject {subject} is already enrolled.")
    try:
        gallery.enroll(subject, _to_recording(accelerometer, gyroscope))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    gallery.save(PathsConfig.gallery_path, subject)
    return {"enrolled": subject}


@app.post("/identify")
def identify(accelerometer: UploadFile, gyroscope: UploadFile) -> dict:
    try:
        subject, distance = gallery.identify(_to_recording(accelerometer, gyroscope))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return {"subject": subject}
