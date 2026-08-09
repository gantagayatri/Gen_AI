"""
DATABRICKS PRODUCTION — STEP E: INFERENCE TABLES + LAKEHOUSE MONITORING
============================================================================
STATUS: Reference implementation. Requires a live Databricks workspace —
cannot run in this offline sandbox.

PURPOSE
    Replace the local SQLite-based logger with fully automatic request/
    response capture, plus a managed monitor that tracks quality and
    drift metrics over time -- observability with no custom logging code.

LIBRARIES USED
    databricks-sdk (WorkspaceClient.quality_monitors)
        -> creates and manages a Lakehouse Monitoring monitor attached to
           a Delta table.
    mlflow (tracing)
        -> mlflow.langchain.autolog() / manual @mlflow.trace decorators
           give step-by-step visibility into each retrieve -> prompt ->
           generate call inside the agent, independent of the aggregate
           metrics Lakehouse Monitoring tracks.

HOW IT WORKS
    1. Inference tables are enabled directly on the Model Serving
       endpoint config (auto_capture_config) -- once enabled, EVERY
       request and response sent to the endpoint is written to a Delta
       table automatically, with no application code required.
    2. quality_monitors.create() attaches a monitor to that table.
       inference_log tells it which columns are the timestamp, the
       model's prediction, and the model version, and at what
       granularity (here, hourly) to aggregate drift/quality metrics.
    3. MLflow Tracing captures the internal retrieve/prompt/generate
       steps of each call -- this is what you'd open to debug WHY a
       specific response was wrong, complementing the aggregate metrics
       Lakehouse Monitoring shows on the dashboard.

WHAT REPLACES WHAT
    src/06_conversation SQLite-style logger  -> automatic inference tables
    manual retrieval_hit_rate() calculation  -> Lakehouse Monitoring
                                                 dashboard + custom metrics
    print()-based tracing in local scripts   -> MLflow Tracing UI
"""

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import MonitorInferenceLog, MonitorInferenceLogProblemType

INFERENCE_TABLE = "lakehouse.serving.rag_assistant_payload"
ASSETS_DIR = "/Shared/rag_assistant_monitoring"
OUTPUT_SCHEMA = "lakehouse.monitoring"


def enable_inference_table_on_endpoint(endpoint_name="rag-assistant-endpoint"):
    """
    In practice this is set via the served entity's auto_capture_config
    at endpoint-creation time (see 04_register_and_serve.py); shown here
    standalone for clarity on what it configures.
    """
    w = WorkspaceClient()
    w.serving_endpoints.update_config(
        name=endpoint_name,
        auto_capture_config={
            "catalog_name": "lakehouse",
            "schema_name": "serving",
            "table_name_prefix": "rag_assistant",
        },
    )
    print(f"Inference table logging enabled for {endpoint_name} -> {INFERENCE_TABLE}")


def create_quality_monitor():
    w = WorkspaceClient()
    monitor = w.quality_monitors.create(
        table_name=INFERENCE_TABLE,
        assets_dir=ASSETS_DIR,
        output_schema_name=OUTPUT_SCHEMA,
        inference_log=MonitorInferenceLog(
            granularities=["1 hour"],
            model_id_col="model_version",
            prediction_col="response",
            timestamp_col="request_time",
            problem_type=MonitorInferenceLogProblemType.PROBLEM_TYPE_CLASSIFICATION,
        ),
    )
    print(f"Created Lakehouse Monitor on {INFERENCE_TABLE} -> dashboard in {ASSETS_DIR}")
    return monitor


# ---------------------------------------------------------------------------
# MLflow Tracing — step-by-step visibility into each RAG/agent call
# ---------------------------------------------------------------------------
# import mlflow
# mlflow.langchain.autolog()  # auto-traces every LangChain component call
#
# # Or trace a custom function explicitly:
# @mlflow.trace(name="rag_chain_answer")
# def answer(question):
#     ...
#
# Once enabled, every retrieval, prompt, and generation call for every
# request shows up in the MLflow Trace UI, timestamped and nested, so a
# specific wrong answer can be traced back to exactly which chunks were
# retrieved and what prompt was actually sent to the model.


if __name__ == "__main__":
    enable_inference_table_on_endpoint()
    create_quality_monitor()
