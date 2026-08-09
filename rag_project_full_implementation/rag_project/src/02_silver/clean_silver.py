"""
STEP 2 — SILVER: CLEANING & GOVERNANCE
=======================================
PURPOSE
    Turn raw Bronze rows into governed, query-safe data:
      - mask PII (emails, phone numbers) so it never reaches embeddings
        or an LLM prompt downstream
      - deduplicate on content hash
      - tag each row with a sensitivity classification (mirrors Unity
        Catalog column/row-level governance tags in production)
    This is the layer where "raw" becomes "safe to build features from."

LIBRARIES USED
    pyspark.sql.functions  -> udf() to wrap plain Python functions
                               (regex-based masking) as distributed
                               Spark operations
    re                      -> regex pattern matching for emails/phones
    hashlib (via F.md5)     -> content hashing for deduplication

HOW IT WORKS
    1. mask_pii_udf: a regex-based UDF that finds email addresses and
       US-style phone numbers in text and replaces them with
       [EMAIL_REDACTED] / [PHONE_REDACTED].
    2. classify_udf: assigns a sensitivity_tag based on source file name
       — hr_leave_policy.txt is confidential_hr (compensation/leave data),
       everything else is internal. In production this would likely be a
       lookup against a governance catalog rather than a filename rule.
    3. content_hash = md5(clean_text) is used with dropDuplicates() to
       remove exact-duplicate content that may have been ingested twice.

WHY THIS RUNS BEFORE EMBEDDING (GOLD)
    Anything not masked here will get embedded, indexed, and potentially
    surfaced verbatim in a chatbot answer downstream. Silver is the last
    point where you have full control over what enters the retrieval
    pipeline — so PII removal has to happen here, not later.
"""

import os
import re
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

BRONZE_DOCS_IN = os.path.join(os.path.dirname(__file__), "..", "..", "data", "bronze", "docs")
BRONZE_TICKETS_IN = os.path.join(os.path.dirname(__file__), "..", "..", "data", "bronze", "tickets")
SILVER_DOCS_OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "silver", "docs")
SILVER_TICKETS_OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "silver", "tickets")

EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_RE = re.compile(r"(\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})|(ext\.?\s?\d{3,5})")


def mask_pii(text):
    if text is None:
        return text
    text = EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    text = PHONE_RE.sub("[PHONE_REDACTED]", text)
    return text


def classify_sensitivity(source_file):
    if source_file is None:
        return "internal"
    if "hr_leave_policy" in source_file:
        return "confidential_hr"
    return "internal"


def get_spark():
    return (
        SparkSession.builder
        .appName("SilverCleaning")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )


def clean_documents(spark):
    mask_pii_udf = F.udf(mask_pii, StringType())
    classify_udf = F.udf(classify_sensitivity, StringType())

    df = spark.read.parquet(BRONZE_DOCS_IN)
    silver_df = (
        df.withColumn("clean_text", mask_pii_udf(F.col("raw_text")))
        .withColumn("sensitivity_tag", classify_udf(F.col("_source_file")))
        .withColumn("content_hash", F.md5(F.col("clean_text")))
        .withColumn("doc_id", F.md5(F.col("_source_file")))
        .dropDuplicates(["content_hash"])
    )
    silver_df.write.mode("overwrite").parquet(SILVER_DOCS_OUT)
    print(f"[SILVER] Cleaned & governed {silver_df.count()} documents -> {SILVER_DOCS_OUT}")
    return silver_df


def clean_tickets(spark):
    mask_pii_udf = F.udf(mask_pii, StringType())

    df = spark.read.parquet(BRONZE_TICKETS_IN)
    silver_df = (
        df.withColumn("clean_description", mask_pii_udf(F.col("description")))
        .withColumn("requester_email_masked", mask_pii_udf(F.col("requester_email")))
        .withColumn("sensitivity_tag", F.lit("internal"))
        .drop("requester_email")  # raw PII column dropped after masking
    )
    silver_df.write.mode("overwrite").parquet(SILVER_TICKETS_OUT)
    print(f"[SILVER] Cleaned & governed {silver_df.count()} ticket rows -> {SILVER_TICKETS_OUT}")
    return silver_df


if __name__ == "__main__":
    spark = get_spark()

    docs_df = clean_documents(spark)
    docs_df.select("doc_id", "_source_file", "sensitivity_tag").show(truncate=False)

    tickets_df = clean_tickets(spark)
    print("--- PII masking proof (ticket T-1006 originally had a phone number) ---")
    tickets_df.filter(F.col("ticket_id") == "T-1006").select(
        "ticket_id", "clean_description", "requester_email_masked"
    ).show(truncate=False)

    spark.stop()
