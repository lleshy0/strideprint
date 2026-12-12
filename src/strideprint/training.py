from dataclasses import asdict

import click
import mlflow
import pyspark.sql.functions as F
from pyspark.sql import SparkSession

from strideprint.config import DataConfig, ModelConfig, PathsConfig, run_config
from strideprint.evaluate import evaluate, train_test_split_on_subjects
from strideprint.features import get_features
from strideprint.model import Model
from strideprint.preprocessing import get_data_filtered, get_preprocessed


@click.command()
@click.option("--preprocess", is_flag=True, help="Flag argument for running Preprocessing step.")
@click.option("--extract_features", is_flag=True, help="Flag argument for running Feature Extraction step.")
@click.option("--train", is_flag=True, help="Flag argument for running Training step.")
def main(preprocess: bool, extract_features: bool, train: bool):  # pragma: no cover
    if preprocess:
        data = get_preprocessed()
        data.write.parquet(PathsConfig.preprocessed_data_path, mode="overwrite")

    if extract_features:
        spark = SparkSession.builder.master(run_config.spark_master_url).getOrCreate()
        data = spark.read.parquet(PathsConfig.preprocessed_data_path)
        data = get_features(data)
        data.write.parquet(PathsConfig.features_data_path, mode="overwrite")

    if train:
        spark = SparkSession.builder.master(run_config.spark_master_url).getOrCreate()
        features = spark.read.parquet(PathsConfig.features_data_path)

        # train/test split
        subjects = sorted(row["subject"] for row in features.select("subject").distinct().collect())
        train_subjects, test_subjects = train_test_split_on_subjects(subjects, 0.8)

        # train and log to mlflow
        mlflow.set_experiment(ModelConfig.experiment_name)
        with mlflow.start_run():
            mlflow.log_params(asdict(DataConfig()))
            mlflow.log_param("max_match_distance", ModelConfig.max_match_distance)

            train_features = features.filter(F.col("subject").isin(train_subjects)).toPandas()
            model = Model().fit(train_features)
            model.max_match_distance = ModelConfig.max_match_distance

            raw = get_data_filtered(spark.read.parquet(PathsConfig.raw_data_path)).toPandas()
            accuracy = evaluate(
                model, raw[raw["subject"].isin(train_subjects)], raw[raw["subject"].isin(test_subjects)]
            )
            mlflow.log_metric("test_accuracy", accuracy)

            version = model.log(ModelConfig.registered_name)
            if accuracy < ModelConfig.minimum_accuracy:
                raise click.ClickException(
                    f"Test accuracy {accuracy} is below {ModelConfig.minimum_accuracy}, version {version} not promoted."
                )
            mlflow.MlflowClient().set_registered_model_alias(ModelConfig.registered_name, ModelConfig.alias, version)


if __name__ == "__main__":  # pragma: no cover
    main()
