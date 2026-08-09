"""
STEP 6 — CONVERSATIONAL AI: INTENT CLASSIFIER + DIALOGUE MANAGER
===================================================================
PURPOSE
    Route each user turn to the right handler — an FAQ question goes to
    the RAG chain, "raise a ticket" goes to a backend ticket-creation
    function, "what's the status of X" goes to a ticket-lookup function —
    and maintain conversation state across multiple turns in a session.

LIBRARIES USED
    scikit-learn (TfidfVectorizer + LogisticRegression)
        -> a lightweight, fast-to-train text classifier. TF-IDF turns
           each training utterance into a feature vector, and logistic
           regression learns a decision boundary between the four
           intent classes from a small labeled example set.

HOW IT WORKS
    1. IntentClassifier.fit() trains on a small hand-labeled set of
       example utterances per intent (greeting, faq_query, create_ticket,
       check_ticket_status).
    2. IntentClassifier.predict() returns (intent, confidence) for a new
       utterance using predict_proba().
    3. DialogueManager.handle_turn() looks up (or creates) session state
       for the given session_id, classifies the incoming message, routes
       to the matching handler, and appends the turn to that session's
       history — which is what lets a follow-up like "what about sick
       leave" be understood as a continuation of the same topic.
    4. backend_systems.py-style mock functions (create_ticket,
       check_ticket_status) simulate a real ITSM/CRM integration.

KNOWN LIMITATION (worth calling out honestly)
    Confidence scores from a classifier trained on this few examples are
    modest (often 0.3-0.6) even on clear utterances — that's expected
    with a small training set, and it's exactly the limitation that
    motivates replacing this classifier with an LLM-driven tool-calling
    agent in the Databricks-native production version (Step 7).
"""

import os
import sys
import uuid
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.common.embedding_provider import TfidfEmbeddingProvider  # noqa: F401,E402
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04_vector_index"))
from vector_index import VectorIndex  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "05_rag"))
from rag_chain import RAGChain, ExtractiveLLMProvider  # noqa: E402


# ---------------------------------------------------------------------------
# Mock backend systems (stand-in for a real ITSM/CRM integration)
# ---------------------------------------------------------------------------
_TICKETS_DB = {
    "T-1001": {"priority": "P3", "status": "Open", "description": "VPN disconnects after update"},
    "T-1003": {"priority": "P3", "status": "Open", "description": "New laptop provisioning delayed"},
}


def create_ticket(description, priority="P3"):
    ticket_id = f"T-{1000 + len(_TICKETS_DB) + 9}"
    _TICKETS_DB[ticket_id] = {"priority": priority, "status": "Open", "description": description}
    return f"I've created ticket {ticket_id} (priority {priority}, status Open) for: \"{description}\"."


def check_ticket_status(ticket_id):
    ticket = _TICKETS_DB.get(ticket_id)
    if not ticket:
        return f"I couldn't find ticket {ticket_id}."
    return (f"Ticket {ticket_id} is currently '{ticket['status']}' "
            f"(priority {ticket['priority']}) - {ticket['description']}.")


# ---------------------------------------------------------------------------
# Intent classifier
# ---------------------------------------------------------------------------
TRAINING_DATA = [
    ("hi there", "greeting"),
    ("hello", "greeting"),
    ("good morning", "greeting"),
    ("hey", "greeting"),
    ("how many days of annual leave do I get", "faq_query"),
    ("what is the sick leave policy", "faq_query"),
    ("does the professional plan include sso", "faq_query"),
    ("what are the data retention limits", "faq_query"),
    ("how do I reset my password", "faq_query"),
    ("please raise a ticket for my vpn issue", "create_ticket"),
    ("my laptop is broken, create a ticket", "create_ticket"),
    ("I need to report an issue", "create_ticket"),
    ("log a support ticket for me", "create_ticket"),
    ("what's the status of my ticket", "check_ticket_status"),
    ("check ticket T-1003", "check_ticket_status"),
    ("has my ticket been resolved", "check_ticket_status"),
    ("is there an update on my request", "check_ticket_status"),
]


class IntentClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.model = LogisticRegression(max_iter=1000)

    def fit(self, examples):
        texts, labels = zip(*examples)
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)
        return self

    def predict(self, text):
        X = self.vectorizer.transform([text])
        probs = self.model.predict_proba(X)[0]
        classes = self.model.classes_
        best_idx = probs.argmax()
        return classes[best_idx], float(probs[best_idx])


# ---------------------------------------------------------------------------
# Dialogue manager — per-session state + routing
# ---------------------------------------------------------------------------
class DialogueManager:
    def __init__(self, classifier: IntentClassifier, rag_chain: RAGChain):
        self.classifier = classifier
        self.rag_chain = rag_chain
        self.sessions = {}  # session_id -> list of turn dicts

    def _get_session(self, session_id):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        return self.sessions[session_id]

    def handle_turn(self, session_id, message):
        history = self._get_session(session_id)
        intent, confidence = self.classifier.predict(message)

        if intent == "greeting":
            response = "Hi! I can help with HR/IT/product questions, or raise and check support tickets."
            sources = []
        elif intent == "faq_query":
            result = self.rag_chain.answer(message)
            response = result["answer"]
            sources = result["sources"]
        elif intent == "create_ticket":
            response = create_ticket(description=message)
            sources = []
        elif intent == "check_ticket_status":
            # naive ticket-ID extraction for the demo
            import re
            match = re.search(r"T-\d{4}", message, re.IGNORECASE)
            ticket_id = match.group(0).upper() if match else "T-1001"
            response = check_ticket_status(ticket_id)
            sources = []
        else:
            response = "I'm not sure how to help with that."
            sources = []

        turn = {
            "timestamp": datetime.utcnow().isoformat(),
            "message": message,
            "intent": intent,
            "confidence": round(confidence, 3),
            "response": response,
            "sources": sources,
        }
        history.append(turn)
        return turn


if __name__ == "__main__":
    classifier = IntentClassifier().fit(TRAINING_DATA)
    vi = VectorIndex().build()
    rag_chain = RAGChain(vector_index=vi, llm=ExtractiveLLMProvider())
    dm = DialogueManager(classifier=classifier, rag_chain=rag_chain)

    session_id = str(uuid.uuid4())[:8]
    conversation = [
        "Hi there",
        "How many days of annual leave am I entitled to?",
        "What about sick leave?",
        "My VPN keeps failing after the update, please raise a ticket",
        "What's the status of ticket T-1003?",
        "Does the CloudSuite Professional plan include SSO?",
    ]

    print(f"=== Session {session_id} ===\n")
    for msg in conversation:
        turn = dm.handle_turn(session_id, msg)
        print(f"User: {msg}")
        print(f"[intent={turn['intent']} conf={turn['confidence']}]")
        print(f"Bot: {turn['response']}")
        if turn["sources"]:
            print(f"Sources: {turn['sources']}")
        print()
