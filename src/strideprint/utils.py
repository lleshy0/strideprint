import os
from os import PathLike
from typing import BinaryIO

import pandas as pd


def read_phyphox(source: str | PathLike | BinaryIO, sensor: str) -> pd.DataFrame:
    data = pd.read_csv(source)
    if data.shape[1] != 4:
        raise ValueError(f"Expected a phyphox CSV with 4 columns (time, x, y, z), got {data.shape[1]}.")
    data = data.apply(pd.to_numeric)  # this also raises if any value is not a number
    return pd.DataFrame(
        {
            "subject": 0,
            "activity": "A",
            "timestamp": (data.iloc[:, 0] * 1e9).astype("int64"),
            "x": data.iloc[:, 1],
            "y": data.iloc[:, 2],
            "z": data.iloc[:, 3],
            "sensor": sensor,
        }
    )


def phyphox_to_recording(dir: str):
    gyro = read_phyphox(os.path.join(dir, "Gyroscope.csv"), "gyro")
    accel = read_phyphox(os.path.join(dir, "Accelerometer.csv"), "accel")

    return pd.concat([gyro, accel], ignore_index=True)
