"""
chat.py
API routes for the chat endpoint, health check, and conversation management.
"""

import logging
from fastapi import APIRouter, HTTPException
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ClearRequest,
    ErrorResponse,
    HealthResponse,
)
from app.services.rag_service import process_query
from app.vectorstore.store import clear_session, chunk_count

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/api/chat",
    response_model=ChatResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Validation error"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
    summary="Send a chat message",
    description="Process a user message through the RAG pipeline and return a grounded response.",
)
async def chat(req: ChatRequest):
    """
    Main chat endpoint.
    1. Validates request payload
    2. Runs RAG pipeline (embed → retrieve → LLM)
    3. Returns grounded response with metadata
    """
    logger.info(f"[Chat] Incoming message from session={req.sessionId[:12]}")

    result = process_query(req.sessionId, req.message)

    if result["error"]:
        logger.error(f"[Chat] Error: {result['error']}")
        raise HTTPException(status_code=500, detail=result["error"])

    return ChatResponse(
        reply=result["reply"],
        tokensUsed=result["tokens_used"],
        retrievedChunks=result["retrieved_chunks"],
        bestScore=result["best_score"],
    )


@router.post(
    "/api/clear",
    summary="Clear conversation history",
    description="Clear the conversation history for a specific session.",
)
async def clear_history(req: ClearRequest):
    """Clear all conversation history for the given session ID."""
    clear_session(req.sessionId)
    logger.info(f"[Chat] Cleared history for session={req.sessionId[:12]}")
    return {"message": "Conversation history cleared."}


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check if the server is running and how many chunks are loaded.",
)
async def health():
    """Health check endpoint — returns server status and loaded chunk count."""
    return HealthResponse(status="healthy", chunks_loaded=chunk_count())


@router.get(
    "/api/health",
    response_model=HealthResponse,
    summary="Health check (alternate path)",
    description="Alternate health check path.",
    include_in_schema=False,
)
async def health_alt():
    """Alternate health check endpoint at /api/health."""
    return HealthResponse(status="healthy", chunks_loaded=chunk_count())
