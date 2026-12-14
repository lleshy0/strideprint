import numpy as np
import pandas as pd
import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import FloatType, IntegerType, LongType, StringType, StructField, StructType

from strideprint.config import DataConfig, PathsConfig, run_config

STEP_NS = 1_000_000_000 // DataConfig.sample_rate_hz
PREPROCESSED_SCHEMA = StructType(
    [
        StructField("subject", IntegerType()),
        StructField("activity", StringType()),
        StructField("timestamp", LongType()),
        StructField("accel_x", FloatType()),
        StructField("accel_y", FloatType()),
        StructField("accel_z", FloatType()),
        StructField("gyro_x", FloatType()),
        StructField("gyro_y", FloatType()),
        StructField("gyro_z", FloatType()),
    ]
)


def get_data_filtered(data: DataFrame) -> DataFrame:
    """Keep only readings for activities and sensors specified in the config."""
    return data.where((F.col("activity").isin(*DataConfig.activities)) & (F.col("sensor").isin(*DataConfig.sensors)))


def resample_recording(recording: pd.DataFrame) -> pd.DataFrame:
    """Resample the accel and gyro readings of a recording onto a shared evenly spaced grid."""
    accel = recording[recording["sensor"] == "accel"].sort_values("timestamp")
    gyro = recording[recording["sensor"] == "gyro"].sort_values("timestamp")
    start = max(accel["timestamp"].iloc[0], gyro["timestamp"].iloc[0])
    end = min(accel["timestamp"].iloc[-1], gyro["timestamp"].iloc[-1])
    grid = np.arange(start, end, STEP_NS)

    resampled = pd.DataFrame(
        {
            "subject": recording["subject"].iloc[0],
            "activity": recording["activity"].iloc[0],
            "timestamp": grid,
        }
    )
    for sensor, readings in (("accel", accel), ("gyro", gyro)):
        for axis in "xyz":
            resampled[f"{sensor}_{axis}"] = np.interp(grid, readings["timestamp"], readings[axis]).astype("float32")
    return resampled


def _get_data_resampled(data: DataFrame) -> DataFrame:
    """Resample each (subject, activity) recording to the rate defined in config."""
    return data.groupBy("subject", "activity").applyInPandas(resample_recording, schema=PREPROCESSED_SCHEMA)


def get_subjects_sampled(data: DataFrame, fraction: float) -> DataFrame:
    """Keep a specified fraction of the subjects."""
    if fraction >= 1.0:
        return data
    subjects = data.select("subject").distinct().sample(fraction=fraction, seed=DataConfig.random_seed)
    return data.join(subjects, "subject")


def get_preprocessed() -> DataFrame:
    """Full preprocessing pipeline for the WISDM dataset. Samples subjects, filters by activity and sensor, then resamples readings."""
    spark = SparkSession.builder.master(run_config.spark_master_url).getOrCreate()
    raw = spark.read.parquet(PathsConfig.raw_data_path)
    data = get_subjects_sampled(raw, run_config.data_fraction_to_use)
    data = get_data_filtered(data)
    data = _get_data_resampled(data)

    return data
