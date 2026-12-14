import os
from dataclasses import dataclass


@dataclass(frozen=True)
class PathsConfig:
    source_data_path: str = "data/wisdm-dataset/raw/phone/"
    raw_data_path: str = "data/raw"
    preprocessed_data_path: str = "data/intermediate/preprocessed/"
    features_data_path: str = "data/intermediate/features/"
    gallery_path: str = "data/gallery/"


@dataclass(frozen=True)
class DataConfig:
    activities: tuple[str, ...] = ("A",)
    sensors: tuple[str, ...] = ("accel", "gyro")
    sample_rate_hz: int = 20
    window_length_seconds: int = 10
    window_overlap_fraction: float = 0.5
    random_seed: int = 0


@dataclass(frozen=True)
class ModelConfig:
    # the max match distance refers to the distance from the probe to the closest existing centroid, to consider the probe an unknown subject
    # here, chosen by hand based on the histogram of distances to true/false positive centroids computed on validation subjects
    # a better alternative would be to automate the process of choosing the threshold in evaluate.py based on e.g. some desired true/false positive ratio
    # however, I decided this is out of scope for now
    max_match_distance: float = 4.0
    experiment_name: str = "strideprint"
    registered_name: str = "strideprint"
    alias: str = os.getenv("MODEL_ALIAS", "champion")
    minimum_accuracy: float = float(os.getenv("MINIMUM_ACCURACY", "0.9"))


@dataclass(frozen=True)
class _RunConfig:
    """This class should not be used directly without instantiation. Always use the run_config in this module"""

    app_name: str = "strideprint"
    spark_master_url: str = "local[2]"
    data_fraction_to_use: float = float(os.getenv("DATA_FRACTION", "1.0"))


run_config = _RunConfig()
