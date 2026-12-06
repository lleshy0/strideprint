from dataclasses import dataclass


@dataclass(frozen=True)
class PathsConfig:
    source_data_path: str = "data/wisdm-dataset/raw/phone/"
    raw_data_path: str = "data/raw"
    preprocessed_data_path: str = "data/intermediate/preprocessed/"
    features_data_path: str = "data/intermediate/features/"

@dataclass(frozen=True)
class DataConfig:
    activities: tuple[str, ...] = ("A",)
    sensors: tuple[str, ...] = ("accel", "gyro")
    sample_rate_hz: int = 20

@dataclass(frozen=True)
class _RunConfig:
    """This class should not be used directly without instantiation. Always use the run_config in this module"""
    app_name: str = "strideprint"
    spark_master_url: str = "local[2]"
    data_fraction_to_use: float = 1.0


run_config = _RunConfig()