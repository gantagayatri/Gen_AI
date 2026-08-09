"""
RUN THE FULL LOCAL PIPELINE END TO END
=========================================
Runs Steps 1-6 in order: Bronze -> Silver -> Gold -> Vector Index -> RAG ->
Conversation. Each step writes its output to disk, so you can also run any
individual step's file directly once earlier steps have produced their
output (see README.md for the full step-by-step guide).

USAGE
    python run_pipeline.py
"""

import subprocess
import sys
import os

STEPS = [
    ("Step 1 — Bronze Ingestion", "src/01_bronze/ingest_bronze.py"),
    ("Step 2 — Silver Cleaning & Governance", "src/02_silver/clean_silver.py"),
    ("Step 3 — Gold Chunking & Embeddings", "src/03_gold/build_gold_embeddings.py"),
    ("Step 4 — Vector Index (FAISS)", "src/04_vector_index/vector_index.py"),
    ("Step 5 — RAG Chain", "src/05_rag/rag_chain.py"),
    ("Step 6 — Conversation (Intent + Dialogue Manager)", "src/06_conversation/dialogue_manager.py"),
]

ROOT = os.path.dirname(os.path.abspath(__file__))

for title, script in STEPS:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    result = subprocess.run([sys.executable, script], cwd=ROOT)
    if result.returncode != 0:
        print(f"\n[FAILED] {title} — stopping pipeline.")
        sys.exit(1)

print("\n" + "=" * 78)
print("PIPELINE COMPLETE — all 6 local steps ran successfully.")
print("Next: see src/07_databricks_production/ for the production-deployment")
print("reference code (Vector Search, Agent Framework, Model Serving,")
print("Monitoring), which requires a live Databricks workspace to execute.")
print("=" * 78)
