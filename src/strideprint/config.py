from dataclasses import dataclass


@dataclass(frozen=True)
class PathsConfig:
    source_data_path: str = "data/wisdm-dataset/raw/phone/"
    raw_data_path: str = "data/raw"
    preprocessed_data_path: str = "data/intermediate/preprocessed/"
    features_data_path: str = "data/intermediate/features/"
    models_path: str = "models/"
    gallery_path: str = "data/gallery/"


@dataclass(frozen=True)
class DataConfig:
    activities: tuple[str, ...] = ("A",)
    sensors: tuple[str, ...] = ("accel", "gyro")
    sample_rate_hz: int = 20
    window_length_seconds: int = 10
    window_overlap_fraction: float = 0.5


@dataclass(frozen=True)
class ModelConfig:
    # the threshold refers to the distance between the probe/query, and the closest centroid, to consider the probe an unknown subject
    # here, chosen by hand based on the histogram of distances to true/false positive centroids computed on validation subjects
    # an alternative would be to automate the process of choosing the threshold in evaluate.py based on e.g. some desired true/false positive ratio
    distance_threshold: float = 6.0


@dataclass(frozen=True)
class _RunConfig:
    """This class should not be used directly without instantiation. Always use the run_config in this module"""

    app_name: str = "strideprint"
    spark_master_url: str = "local[2]"
    data_fraction_to_use: float = 1.0


run_config = _RunConfig()
