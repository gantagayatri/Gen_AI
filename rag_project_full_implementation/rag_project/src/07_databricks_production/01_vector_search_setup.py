"""
DATABRICKS PRODUCTION — STEP A: VECTOR SEARCH
================================================
STATUS: Reference implementation. Requires a live Databricks workspace
with Vector Search enabled — cannot run in this offline sandbox.

PURPOSE
    Replace the local FAISS index (src/04_vector_index) with a managed,
    auto-refreshing Databricks Vector Search index built directly on the
    Gold Delta table, so the index never goes stale as source documents
    change.

LIBRARIES USED
    databricks-vectorsearch  -> official SDK for creating and querying
                                 Vector Search endpoints and indexes.

HOW IT WORKS
    1. A Vector Search *endpoint* is the compute layer (like a small
       serving cluster dedicated to similarity search).
    2. A Delta Sync Index is bound to a source Delta table. Because the
       Gold table has Change Data Feed enabled, the index can pick up
       inserts/updates/deletes automatically (pipeline_type="TRIGGERED"
       for periodic sync, or "CONTINUOUS" for near-real-time).
    3. embedding_source_column tells Vector Search which column to embed
       — it calls the specified embedding model endpoint itself, so you
       don't compute embeddings yourself the way Step 3 did locally.
    4. similarity_search() takes the place of VectorIndex.search() from
       Step 4 — same concept (top-k nearest neighbors), same
       "filters" mechanism as our allowed_tags parameter, but running as
       a managed service instead of an in-process FAISS index.

PREREQUISITE (run once, in a Databricks notebook)
    ALTER TABLE lakehouse.gold.doc_embeddings SET TBLPROPERTIES
      (delta.enableChangeDataFeed = true);
"""

from databricks.vector_search.client import VectorSearchClient

VS_ENDPOINT_NAME = "rag_assistant_endpoint"
SOURCE_TABLE = "lakehouse.gold.doc_embeddings"      # output of Step 3, as a Delta table
INDEX_NAME = "lakehouse.gold.doc_embeddings_index"
EMBEDDING_MODEL_ENDPOINT = "databricks-bge-large-en"  # Databricks-hosted embedding model


def setup_vector_search():
    client = VectorSearchClient()

    # 1. Create (or reuse) the serving endpoint for vector search compute.
    existing = [e["name"] for e in client.list_endpoints().get("endpoints", [])]
    if VS_ENDPOINT_NAME not in existing:
        client.create_endpoint(name=VS_ENDPOINT_NAME, endpoint_type="STANDARD")
        print(f"Created Vector Search endpoint: {VS_ENDPOINT_NAME}")

    # 2. Create the Delta Sync Index bound to the Gold table.
    index = client.create_delta_sync_index(
        endpoint_name=VS_ENDPOINT_NAME,
        source_table_name=SOURCE_TABLE,
        index_name=INDEX_NAME,
        pipeline_type="TRIGGERED",        # or "CONTINUOUS" for near-real-time sync
        primary_key="chunk_id",
        embedding_source_column="chunk_text",
        embedding_model_endpoint_name=EMBEDDING_MODEL_ENDPOINT,
    )
    print(f"Created Delta Sync Index: {INDEX_NAME}")
    return index


def similarity_search_example(index, question, allowed_tags=None):
    """Equivalent to VectorIndex.search() from the local Step 4 build."""
    filters = {"sensitivity_tag": allowed_tags} if allowed_tags else None
    results = index.similarity_search(
        query_text=question,
        columns=["chunk_text", "source_file", "sensitivity_tag"],
        num_results=3,
        filters=filters,
    )
    return results


if __name__ == "__main__":
    index = setup_vector_search()
    results = similarity_search_example(
        index,
        "how many days of annual leave do I get",
        allowed_tags=["internal", "confidential_hr"],
    )
    for row in results["result"]["data_array"]:
        print(row)
