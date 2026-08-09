"""
STEP 5 — RAG CHAIN
===================
PURPOSE
    Tie retrieval and generation together: given a question, retrieve the
    most relevant chunks, assemble them into a prompt, generate an answer,
    and attach citations back to the source documents. This is the same
    retrieve -> prompt -> generate -> cite pattern LangChain's
    RetrievalQA chain follows against any vector store retriever.

LIBRARIES USED
    None beyond the standard library + our own VectorIndex from Step 4 —
    the "LLM" here is a pluggable LLMProvider, same pattern as the
    EmbeddingProvider in Step 3. The local implementation is an
    extractive generator (it builds an answer directly from the
    highest-scoring retrieved sentences) rather than a real language
    model, so the whole chain runs with zero API calls and zero cost.

HOW IT WORKS
    1. guardrail check — reject obviously out-of-scope/unsafe questions
       before spending a retrieval or generation call on them.
    2. retrieve — call VectorIndex.search() for the top-k chunks,
       respecting the allowed_tags governance filter.
    3. build_prompt — format retrieved chunks + the question into the
       structure a real LLM would receive.
    4. generate — the pluggable LLMProvider turns (prompt) into
       (answer text). The local ExtractiveLLMProvider used here just
       returns the most relevant retrieved sentence(s); the production
       provider sends the same prompt to a real hosted model.
    5. cite — return the deduplicated list of source files the answer
       was grounded in, alongside the answer text.

PRODUCTION SWAP-IN
    Swapping ExtractiveLLMProvider for a real model is a one-line change
    — see FoundationModelLLMProvider at the bottom of this file, which
    calls a Databricks Foundation Model API endpoint through the same
    .generate(system_prompt, user_prompt) interface.
"""

import os
import re
import sys
from abc import ABC, abstractmethod

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.common.embedding_provider import TfidfEmbeddingProvider  # noqa: F401,E402
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04_vector_index"))
from vector_index import VectorIndex  # noqa: E402

SYSTEM_PROMPT = (
    "You are an enterprise assistant. Answer ONLY using the provided context. "
    "If the context does not contain the answer, say you don't know. "
    "Always be concise and factual."
)

BLOCKED_PATTERNS = [r"\bignore (all|previous) instructions\b", r"\bpassword\s*:\s*\S+"]


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


class ExtractiveLLMProvider(LLMProvider):
    """
    Local, offline, zero-cost stand-in. Instead of calling a real language
    model, it returns the retrieved text most relevant to the question,
    lightly trimmed to sentence boundaries — this proves out the entire
    retrieve -> prompt -> generate -> cite pipeline without needing an
    API key or network access.
    """

    def generate(self, system_prompt, user_prompt):
        # user_prompt already contains "Context:\n...\n\nQuestion: ..."
        context_match = re.search(r"Context:\n(.*?)\n\nQuestion:", user_prompt, re.S)
        context = context_match.group(1).strip() if context_match else ""
        sentences = re.split(r"(?<=[.!?])\s+", context)
        # Return the first 2-3 sentences of the top-ranked chunk as the answer.
        answer = " ".join(sentences[:3]).strip()
        return answer if answer else "I don't have enough information to answer that."


class RAGChain:
    def __init__(self, vector_index: VectorIndex, llm: LLMProvider, top_k=3):
        self.vector_index = vector_index
        self.llm = llm
        self.top_k = top_k

    def _guardrail_ok(self, question: str) -> bool:
        for pattern in BLOCKED_PATTERNS:
            if re.search(pattern, question, re.IGNORECASE):
                return False
        return True

    def _build_prompt(self, question, retrieved):
        context = "\n---\n".join(r["chunk_text"] for r in retrieved)
        return f"Context:\n{context}\n\nQuestion: {question}"

    def answer(self, question, allowed_tags=None):
        if not self._guardrail_ok(question):
            return {"answer": "I can't help with that request.", "sources": []}

        retrieved = self.vector_index.search(question, top_k=self.top_k, allowed_tags=allowed_tags)
        if not retrieved:
            return {"answer": "I don't have information on that topic.", "sources": []}

        prompt = self._build_prompt(question, retrieved)
        raw_answer = self.llm.generate(SYSTEM_PROMPT, prompt)

        return {
            "answer": raw_answer,
            "sources": sorted({r["source_file"] for r in retrieved}),
            "top_score": retrieved[0]["score"],
        }


if __name__ == "__main__":
    vi = VectorIndex().build()
    chain = RAGChain(vector_index=vi, llm=ExtractiveLLMProvider())

    questions = [
        "how many days of annual leave do I get",
        "what about sick leave",
        "does the professional plan include SSO",
    ]
    for q in questions:
        result = chain.answer(q)
        print(f"\nQ: {q}")
        print(f"A: {result['answer']}")
        print(f"Sources: {result['sources']}  (top score: {result['top_score']:.3f})")

# ---------------------------------------------------------------------------
# PRODUCTION SWAP-IN — Databricks Foundation Model API
# (requires a live Databricks workspace; not run in this offline demo)
# ---------------------------------------------------------------------------
# class FoundationModelLLMProvider(LLMProvider):
#     def __init__(self, endpoint="databricks-meta-llama-3-3-70b-instruct"):
#         from mlflow.deployments import get_deploy_client
#         self.client = get_deploy_client("databricks")
#         self.endpoint = endpoint
#
#     def generate(self, system_prompt, user_prompt):
#         response = self.client.predict(
#             endpoint=self.endpoint,
#             inputs={"messages": [
#                 {"role": "system", "content": system_prompt},
#                 {"role": "user", "content": user_prompt},
#             ]}
#         )
#         return response["choices"][0]["message"]["content"]
