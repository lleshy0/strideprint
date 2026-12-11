from pyspark.sql import SparkSession

import strideprint.gallery
from strideprint.config import PathsConfig, run_config
from strideprint.preprocessing import get_data_filtered

if __name__ == "__main__":
    spark = SparkSession.builder.master(run_config.spark_master_url).getOrCreate()
    recordings = get_data_filtered(spark.read.parquet(PathsConfig.raw_data_path)).toPandas()

    written = strideprint.gallery.seed(recordings, PathsConfig.gallery_path)
    print(f"Seeded {len(written)} subjects into {PathsConfig.gallery_path}")
