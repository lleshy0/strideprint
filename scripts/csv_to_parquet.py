from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import FloatType, IntegerType, LongType, StringType, StructField, StructType

from strideprint.config import PathsConfig

if __name__ == "__main__":
    spark = SparkSession.builder.master("local[2]").getOrCreate()
    schema = StructType(
        [
            StructField("subject", IntegerType()),
            StructField("activity", StringType()),
            StructField("timestamp", LongType()),
            StructField("x", FloatType()),
            StructField("y", FloatType()),
            StructField("z", StringType()),
        ]
    )

    # load
    df_accel = spark.read.csv(PathsConfig.source_data_path + "accel", schema=schema, header=False, mode="FAILFAST")
    df_accel = df_accel.withColumn("sensor", F.lit("accel"))
    df_gyro = spark.read.csv(PathsConfig.source_data_path + "gyro", schema=schema, header=False, mode="FAILFAST")
    df_gyro = df_gyro.withColumn("sensor", F.lit("gyro"))

    # clean data
    df = df_accel.unionByName(df_gyro)
    df = df.withColumn("z", F.regexp_replace("z", ";", "").cast("float"))
    df = df.dropDuplicates()

    # sanity checks
    df = df.cache()
    assert df.dropna().count() == df.count(), "nulls after cleaning"
    assert df.select("subject").distinct().count() == 51, "expected 51 subjects"
    activities = {
        r.activity for r in df.select("activity").distinct().collect()
    }  # WISDM's activity categories run from 'A' to 'S' ('N' missing)
    assert activities == set("ABCDEFGHIJKLMOPQRS"), f"unexpected activities: {activities}"

    # save
    df.write.parquet(PathsConfig.raw_data_path, mode="overwrite", partitionBy="sensor")
