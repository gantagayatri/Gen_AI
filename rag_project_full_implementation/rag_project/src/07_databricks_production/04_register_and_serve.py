"""
DATABRICKS PRODUCTION — STEP D: MLFLOW REGISTRATION + MODEL SERVING
=======================================================================
STATUS: Reference implementation. Requires a live Databricks workspace —
cannot run in this offline sandbox.

PURPOSE
    Package the agent from Step C as a versioned model, register it to
    Unity Catalog, and deploy it as a serverless, autoscaling REST
    endpoint. This single step replaces the FastAPI app + Dockerfile +
    docker-compose + Kubernetes Deployment/Service/Ingress/HPA manifests
    that would otherwise be needed to serve this at scale.

LIBRARIES USED
    mlflow                  -> experiment tracking + model packaging.
                                mlflow.langchain.log_model() knows how to
                                serialize a LangChain AgentExecutor so it
                                can be reloaded and served later.
    databricks-sdk          -> WorkspaceClient gives programmatic access
                                to Databricks workspace resources,
                                including creating/updating Model Serving
                                endpoints.

HOW IT WORKS
    1. mlflow.start_run() + log_model(registered_model_name=...) logs the
       agent as an MLflow model AND registers it directly to the Unity
       Catalog Model Registry in one call — versioning is automatic; a
       second call with the same registered_model_name creates version 2.
    2. WorkspaceClient().serving_endpoints.create() stands up (or
       .update_config() updates) a Model Serving endpoint pointing at
       that registered model version.
    3. scale_to_zero_enabled=True lets the endpoint spin down to zero
       compute when idle and back up on the next request -- the
       trade-off is cold-start latency on that first request, which is
       an acceptable trade for a low-traffic internal tool but would be
       disabled for a latency-sensitive customer-facing endpoint.

WHAT REPLACES WHAT
    Dockerfile + docker-compose.yml   -> not needed; Model Serving
                                          manages the runtime
    k8s Deployment/Service/Ingress    -> not needed; Model Serving
                                          exposes a REST endpoint directly
    k8s HorizontalPodAutoscaler       -> workload_size + scale_to_zero on
                                          the served entity config
"""

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

REGISTERED_MODEL_NAME = "lakehouse.models.rag_assistant_agent"
ENDPOINT_NAME = "rag-assistant-endpoint"


def register_agent(agent_executor):
    """Log + register the agent built in 03_mosaic_agent.py."""
    with mlflow.start_run(run_name="rag_assistant_agent"):
        model_info = mlflow.langchain.log_model(
            agent_executor,
            artifact_path="agent",
            registered_model_name=REGISTERED_MODEL_NAME,
        )
    print(f"Registered {REGISTERED_MODEL_NAME} version {model_info.registered_model_version}")
    return model_info


def deploy_endpoint(model_version: str):
    w = WorkspaceClient()

    config = EndpointCoreConfigInput(
        served_entities=[
            ServedEntityInput(
                entity_name=REGISTERED_MODEL_NAME,
                entity_version=model_version,
                workload_size="Small",       # Small / Medium / Large -- concurrency capacity
                scale_to_zero_enabled=True,  # cold-start trade-off, see docstring above
            )
        ]
    )

    existing = [e.name for e in w.serving_endpoints.list()]
    if ENDPOINT_NAME in existing:
        w.serving_endpoints.update_config(name=ENDPOINT_NAME, served_entities=config.served_entities)
        print(f"Updated existing endpoint: {ENDPOINT_NAME} -> version {model_version}")
    else:
        w.serving_endpoints.create(name=ENDPOINT_NAME, config=config)
        print(f"Created new endpoint: {ENDPOINT_NAME} serving version {model_version}")


def query_endpoint_example():
    """How a front end (e.g. a Databricks App) would call the deployed agent."""
    w = WorkspaceClient()
    response = w.serving_endpoints.query(
        name=ENDPOINT_NAME,
        inputs={"input": "How many days of annual leave do I get?"},
    )
    return response


if __name__ == "__main__":
    from importlib import import_module
    mosaic_agent = import_module("03_mosaic_agent")

    agent_executor = mosaic_agent.build_agent()
    model_info = register_agent(agent_executor)
    deploy_endpoint(model_version=model_info.registered_model_version)
    print(query_endpoint_example())
