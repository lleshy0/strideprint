import pytest
from pyspark.sql import SparkSession


@pytest.fixture(scope="session")
def spark():
    """Spark session shared by all tests."""
    return SparkSession.builder.master("local[2]").getOrCreate()
