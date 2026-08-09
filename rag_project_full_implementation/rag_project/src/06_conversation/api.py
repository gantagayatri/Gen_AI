"""
REST API — wraps the DialogueManager in a FastAPI app.
=========================================================
PURPOSE
    Exposes the conversational assistant over HTTP so any front end
    (web chat widget, Slack bot, mobile app) can call it. This is the
    LOCAL equivalent of what Databricks Model Serving does automatically
    once the agent is registered as an MLflow model — this file exists so
    you can run and test the full conversational flow over a real HTTP
    request/response cycle before ever touching a Databricks workspace.

LIBRARIES USED
    fastapi     -> a modern Python web framework with automatic request
                   validation (via pydantic models) and OpenAPI docs.
    uvicorn     -> the ASGI server that actually runs a FastAPI app.

HOW TO RUN
    uvicorn src.06_conversation.api:app --reload --port 8000
    Then POST to http://localhost:8000/chat with JSON:
        {"session_id": "s1", "message": "How many days of annual leave do I get?"}
"""

import os
import sys
import time

from fastapi import FastAPI
from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.common.embedding_provider import TfidfEmbeddingProvider  # noqa: F401,E402
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04_vector_index"))
from vector_index import VectorIndex  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "05_rag"))
from rag_chain import RAGChain, ExtractiveLLMProvider  # noqa: E402
from dialogue_manager import IntentClassifier, DialogueManager, TRAINING_DATA  # noqa: E402

app = FastAPI(title="Enterprise RAG Assistant API")

# Build the pipeline once at startup, reused across requests.
_classifier = IntentClassifier().fit(TRAINING_DATA)
_vector_index = VectorIndex().build()
_rag_chain = RAGChain(vector_index=_vector_index, llm=ExtractiveLLMProvider())
_dialogue_manager = DialogueManager(classifier=_classifier, rag_chain=_rag_chain)

_feedback_log = []


class ChatRequest(BaseModel):
    session_id: str
    message: str


class FeedbackRequest(BaseModel):
    session_id: str
    turn_index: int
    rating: str  # "up" or "down"


@app.post("/chat")
def chat(req: ChatRequest):
    start = time.time()
    turn = _dialogue_manager.handle_turn(req.session_id, req.message)
    turn["latency_ms"] = round((time.time() - start) * 1000, 2)
    return turn


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    _feedback_log.append(req.dict())
    return {"status": "recorded"}


@app.get("/monitoring/summary")
def monitoring_summary():
    all_turns = [t for session in _dialogue_manager.sessions.values() for t in session]
    if not all_turns:
        return {"total_turns": 0}

    total = len(all_turns)
    by_intent = {}
    for t in all_turns:
        by_intent[t["intent"]] = by_intent.get(t["intent"], 0) + 1

    faq_turns = [t for t in all_turns if t["intent"] == "faq_query"]
    hit_rate = (
        sum(1 for t in faq_turns if t["sources"]) / len(faq_turns) if faq_turns else None
    )

    return {
        "total_turns": total,
        "turns_by_intent": by_intent,
        "retrieval_hit_rate": hit_rate,
        "feedback_count": len(_feedback_log),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
