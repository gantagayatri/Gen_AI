"""
STEP 1 — BRONZE INGESTION
=========================
PURPOSE
    Land raw source files (unstructured docs + structured ticket rows) into
    a Bronze table with zero transformation, tagged with ingestion metadata.
    Bronze is the "as-is" copy of the source — nothing is cleaned, masked,
    or governed here. That happens in Silver. Keeping Bronze untouched means
    you can always re-derive Silver/Gold from scratch if a downstream bug
    is found, and you have a full audit trail of exactly what was received.

LIBRARIES USED
    pyspark.sql        -> distributed dataframe engine. Even on a single
                           laptop, using Spark here means this code is
                           IDENTICAL to what would run on a real multi-node
                           Databricks cluster against millions of files —
                           only the read source changes (local files here,
                           cloud storage + Auto Loader in production).

HOW IT WORKS
    1. spark.read.text() reads each .txt file as one row of raw text
       (wholetext=True keeps the whole document as a single string
       instead of splitting it line-by-line).
    2. spark.read.csv() reads the structured ticket rows with a schema.
    3. Both get an _ingest_ts (ingestion timestamp) and _source_file
       column added — this is the metadata that lets you trace any row,
       at any downstream layer, back to exactly when and from where it
       arrived.
    4. Both are written out as Parquet (Delta in real Databricks) to the
       Bronze zone.

PRODUCTION EQUIVALENT (Databricks Auto Loader)
    Instead of a one-time batch read, production ingestion uses
    spark.readStream.format("cloudFiles") to continuously and
    incrementally ingest new files landing in cloud storage (S3/ADLS/GCS),
    writing to a Delta table with .writeStream(). Auto Loader tracks which
    files it has already processed so re-running the job never duplicates
    data. That equivalent code is shown at the bottom of this file.
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
BRONZE_DOCS_OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "bronze", "docs")
BRONZE_TICKETS_OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "bronze", "tickets")


def get_spark():
    return (
        SparkSession.builder
        .appName("BronzeIngestion")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "2")  # small local demo, keep it light
        .getOrCreate()
    )


def ingest_documents(spark):
    """Read raw unstructured .txt documents into Bronze."""
    txt_files = [
        os.path.join(RAW_DIR, f) for f in os.listdir(RAW_DIR) if f.endswith(".txt")
    ]

    df = spark.read.text(txt_files, wholetext=True)
    df = (
        df.withColumnRenamed("value", "raw_text")
        .withColumn("_ingest_ts", F.current_timestamp())
        .withColumn("_source_file", F.input_file_name())
    )
    df.write.mode("overwrite").parquet(BRONZE_DOCS_OUT)
    print(f"[BRONZE] Ingested {df.count()} unstructured documents -> {BRONZE_DOCS_OUT}")
    return df


def ingest_tickets(spark):
    """Read structured ticket rows (CSV) into Bronze."""
    csv_file = os.path.join(RAW_DIR, "tickets.csv")
    df = spark.read.option("header", True).csv(csv_file)
    df = (
        df.withColumn("_ingest_ts", F.current_timestamp())
        .withColumn("_source_file", F.lit("tickets.csv"))
    )
    df.write.mode("overwrite").parquet(BRONZE_TICKETS_OUT)
    print(f"[BRONZE] Ingested {df.count()} structured ticket rows -> {BRONZE_TICKETS_OUT}")
    return df


if __name__ == "__main__":
    spark = get_spark()
    docs_df = ingest_documents(spark)
    tickets_df = ingest_tickets(spark)

    print("\n--- Sample Bronze documents ---")
    docs_df.select("_source_file", "_ingest_ts").show(truncate=False)

    print("--- Sample Bronze tickets ---")
    tickets_df.select("ticket_id", "requester_email", "description").show(5, truncate=False)

    spark.stop()

# ----------------------------------------------------------------------------
# PRODUCTION EQUIVALENT — Databricks Auto Loader (do not run outside Databricks)
# ----------------------------------------------------------------------------
# df = (
#     spark.readStream.format("cloudFiles")
#     .option("cloudFiles.format", "text")
#     .option("cloudFiles.schemaLocation", "/mnt/lakehouse/_schemas/enterprise_docs")
#     .load("abfss://raw@lakehouse.dfs.core.windows.net/enterprise_docs/")
#     .withColumn("_ingest_ts", F.current_timestamp())
#     .withColumn("_source_file", F.col("_metadata.file_path"))
# )
# (
#     df.writeStream.format("delta")
#     .option("checkpointLocation", "/mnt/lakehouse/_checkpoints/bronze_docs")
#     .trigger(availableNow=True)
#     .toTable("lakehouse.bronze.enterprise_docs")
# )
