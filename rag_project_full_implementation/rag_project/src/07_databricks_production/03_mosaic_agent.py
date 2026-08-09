"""
DATABRICKS PRODUCTION — STEP C: MOSAIC AI AGENT FRAMEWORK
=============================================================
STATUS: Reference implementation. Requires a live Databricks workspace —
cannot run in this offline sandbox.

PURPOSE
    Replace the local IntentClassifier + DialogueManager
    (src/06_conversation/dialogue_manager.py) with an LLM-driven,
    tool-calling agent. Instead of a separately trained classifier
    deciding which handler to invoke, the LLM itself reads the
    conversation and the available tool descriptions (from the Unity
    Catalog Functions in Step B) and decides which tool, if any, to call.

LIBRARIES USED
    databricks-langchain    -> ChatDatabricks (LLM wrapper pointed at a
                                Databricks Model Serving / Foundation
                                Model API endpoint) and UCFunctionToolkit
                                (turns UC Functions into LangChain tools
                                automatically, including their parameter
                                schemas and docstrings).
    langchain               -> create_tool_calling_agent + AgentExecutor,
                                the standard LangChain pattern for an LLM
                                that can decide to call zero, one, or
                                multiple tools per turn.

HOW IT WORKS
    1. ChatDatabricks wraps a hosted LLM endpoint behind LangChain's
       standard chat-model interface.
    2. UCFunctionToolkit(function_names=[...]) automatically converts the
       Unity Catalog Functions from Step B into LangChain Tool objects —
       no manual JSON schema writing required, since UC already has the
       typed parameter definitions.
    3. create_tool_calling_agent wires the LLM + tools + a prompt
       template together into an agent that can reason step by step
       about whether to answer directly, call a tool, or ask a
       clarifying question.
    4. AgentExecutor actually runs the agent loop: send messages to the
       LLM, execute any tool calls it requests, feed results back, repeat
       until a final answer is produced.

WHAT REPLACES WHAT (mapping back to the local implementation)
    IntentClassifier.predict()   -> the LLM's own tool-selection reasoning
    DialogueManager.handle_turn  -> AgentExecutor.invoke()
    create_ticket() (Python)     -> lakehouse.tools.create_ticket (UC Function)
    RAGChain.answer()            -> registered as a "rag_search" UC Function
                                     tool, or wired in as a retriever tool
"""

from databricks_langchain import ChatDatabricks, UCFunctionToolkit
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate

LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"

SYSTEM_PROMPT = """You are an enterprise assistant for HR, IT, and product
questions. Use the rag_search tool to answer factual questions grounded in
company documents. Use create_ticket when a user reports an unresolved
issue. Use check_ticket_status when a user asks about an existing ticket.
Always cite your sources when you use rag_search."""


def build_agent():
    llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0.1)

    toolkit = UCFunctionToolkit(
        function_names=[
            "lakehouse.tools.create_ticket",
            "lakehouse.tools.check_ticket_status",
            "lakehouse.tools.rag_search",  # a UC Function wrapping the RAG chain
        ]
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    agent = create_tool_calling_agent(llm, toolkit.tools, prompt)
    return AgentExecutor(agent=agent, tools=toolkit.tools, verbose=True)


if __name__ == "__main__":
    executor = build_agent()

    # Same conversation used in the local demo (src/06_conversation), now
    # routed by the agent's own reasoning instead of a trained classifier.
    conversation = [
        "How many days of annual leave am I entitled to?",
        "What about sick leave?",
        "My VPN keeps failing after the update, please raise a ticket",
        "What's the status of ticket T-1003?",
    ]
    chat_history = []
    for msg in conversation:
        result = executor.invoke({"input": msg, "chat_history": chat_history})
        print(f"User: {msg}")
        print(f"Bot: {result['output']}\n")
        chat_history.append(("human", msg))
        chat_history.append(("ai", result["output"]))
