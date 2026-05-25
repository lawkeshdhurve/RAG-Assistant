"""
rag_service.py
Orchestrates the full RAG pipeline:
  1. Generate query embedding
  2. Retrieve relevant chunks via cosine similarity
  3. Build context from retrieved chunks
  4. Include conversation history
  5. Call LLM with grounded prompt
  6. Return response with metadata
"""

import logging
from app.services.embedding_service import generate_embedding
from app.services.retrieval_service import search, best_score
from app.services.llm_service import call_llm
from app.prompts.templates import build_context_string
from app.vectorstore.store import get_history, add_message

logger = logging.getLogger(__name__)

# Below this threshold, retrieval is considered insufficient
INSUFFICIENT_THRESHOLD = 0.25

# Fallback message when context is insufficient
FALLBACK_MESSAGE = (
    "I could not find enough information in the knowledge base to answer this question."
)


def process_query(session_id: str, user_message: str) -> dict:
    """
    Full RAG pipeline for a user message.

    Pipeline:
        1. Generate embedding for user query
        2. Perform similarity search against vector store
        3. Check if results meet the similarity threshold
        4. Build context string from top-K retrieved chunks
        5. Retrieve session conversation history
        6. Call LLM with context + history + question
        7. Save conversation turn to session history
        8. Return reply with metadata

    Args:
        session_id: Unique session identifier
        user_message: The user's question

    Returns:
        {
            "reply": str,
            "retrieved_chunks": int,
            "best_score": float,
            "tokens_used": int,
            "error": str | None
        }
    """
    logger.info(f"[RAG] Processing query for session={session_id[:12]}...")

    # Step 1: Generate query embedding
    logger.info("[RAG] Step 1: Generating query embedding...")
    query_embedding = generate_embedding(user_message)

    # Step 2: Similarity search
    logger.info("[RAG] Step 2: Performing similarity search...")
    results = search(query_embedding)
    top_score = best_score(results)

    logger.info(
        f"[RAG] Retrieved {len(results)} chunks. "
        f"Best score: {top_score:.4f} (threshold: {INSUFFICIENT_THRESHOLD})"
    )

    # Step 3: Build context string from retrieved chunks
    if results and top_score >= INSUFFICIENT_THRESHOLD:
        context = build_context_string(results)
    else:
        context = ""
        logger.info("[RAG] Score below threshold — context will be empty")

    # Step 4: Get session history
    history = get_history(session_id)
    logger.info(f"[RAG] Session history: {len(history)} messages")

    # Step 5: Call LLM
    logger.info("[RAG] Step 5: Calling LLM...")
    llm_result = call_llm(context, history, user_message)

    if llm_result["error"]:
        logger.error(f"[RAG] LLM error: {llm_result['error']}")
        return {
            "reply": None,
            "retrieved_chunks": len(results),
            "best_score": round(top_score, 4),
            "tokens_used": 0,
            "error": llm_result["error"],
        }

    reply = llm_result["reply"]

    # Step 6: Save conversation turn to history
    add_message(session_id, "user", user_message)
    add_message(session_id, "assistant", reply)

    logger.info(
        f"[RAG] Response generated. "
        f"Chunks: {len(results)}, Score: {top_score:.4f}, "
        f"Tokens: {llm_result['tokens_used']}"
    )

    return {
        "reply": reply,
        "retrieved_chunks": len(results),
        "best_score": round(top_score, 4),
        "tokens_used": llm_result["tokens_used"],
        "error": None,
    }
