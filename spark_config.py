from pyspark.sql import SparkSession
from pyspark.conf import SparkConf
import os

def create_spark_session(app_name="TuCarrito_Analysis"):
    import sys
    
    python_path = sys.executable
    os.environ['PYSPARK_PYTHON'] = python_path
    os.environ['PYSPARK_DRIVER_PYTHON'] = python_path
    
    conf = SparkConf()
    conf.set("spark.app.name", app_name)
    conf.set("spark.master", "local[*]")
    conf.set("spark.executor.memory", "6g")
    conf.set("spark.driver.memory", "6g")
    conf.set("spark.sql.shuffle.partitions", "16")
    conf.set("spark.sql.adaptive.enabled", "true")
    conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")
    conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
    conf.set("spark.sql.autoBroadcastJoinThreshold", "100MB")
    conf.set("spark.sql.broadcastTimeout", "600")
    conf.set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    conf.set("spark.kryo.registrationRequired", "false")
    conf.set("spark.default.parallelism", "16")
    conf.set("spark.sql.files.maxPartitionBytes", "134217728")
    conf.set("spark.pyspark.python", python_path)
    conf.set("spark.pyspark.driver.python", python_path)
    
    spark = SparkSession.builder \
        .config(conf=conf) \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")
    
    print(f"Spark Session creada: {app_name}")
    print(f"  - Versión Spark: {spark.version}")
    print(f"  - Master: {spark.sparkContext.master}")
    print(f"  - Cores disponibles: {spark.sparkContext.defaultParallelism}")
    
    return spark

def stop_spark_session(spark):
    if spark:
        spark.stop()
        print("Spark Session detenida correctamente")

def get_spark_session(app_name="TuCarrito_Analysis"):
    return create_spark_session(app_name)
