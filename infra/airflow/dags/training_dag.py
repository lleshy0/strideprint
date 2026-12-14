import os
from datetime import timedelta

from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from docker.types import Mount

default_args = {
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
    "image": "strideprint:latest",
    "environment": {
        "MLFLOW_TRACKING_URI": "http://mlflow:8080",
        "MODEL_ALIAS": os.environ["MODEL_ALIAS"],
        "MINIMUM_ACCURACY": os.environ["MINIMUM_ACCURACY"],
        "DATA_FRACTION": os.environ["DATA_FRACTION"],
    },
    "mounts": [Mount(source=os.environ["HOST_DATA_DIR"], target="/strideprint/data", type="bind")],
    "docker_url": "unix://var/run/docker.sock",
    "network_mode": "infra_default",
    "mount_tmp_dir": False,
    "auto_remove": "success",
}


dag = DAG("strideprint_training", default_args=default_args)


preprocessing_task = DockerOperator(
    task_id="preprocessing", command="python -m strideprint.training --preprocess", dag=dag
)


feature_extraction_task = DockerOperator(
    task_id="feature_extraction", command="python -m strideprint.training --extract_features", dag=dag
)


training_task = DockerOperator(
    task_id="training",
    command="python -m strideprint.training --train",
    dag=dag,
)


(preprocessing_task >> feature_extraction_task >> training_task)
