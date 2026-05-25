"""
schemas.py
Pydantic request/response models for the API.
"""

from pydantic import BaseModel, field_validator
from typing import Optional


# ─── Request Models ──────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Request body for POST /api/chat"""
    sessionId: str
    message: str

    @field_validator("message")
    @classmethod
    def message_not_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Message field is required")
        if len(v) > 2000:
            raise ValueError("Message too long (max 2000 characters)")
        return v

    @field_validator("sessionId")
    @classmethod
    def session_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("sessionId cannot be empty")
        return v.strip()


class ClearRequest(BaseModel):
    """Request body for POST /api/clear"""
    sessionId: str


# ─── Response Models ─────────────────────────────────────────────────────────

class ChatResponse(BaseModel):
    """Response body for POST /api/chat"""
    reply: str
    tokensUsed: int
    retrievedChunks: int
    bestScore: float


class HealthResponse(BaseModel):
    """Response body for GET /health"""
    status: str
    chunks_loaded: int


class ErrorResponse(BaseModel):
    """Structured error response"""
    error: str


# ─── Internal Data Models ────────────────────────────────────────────────────

class ChunkMetadata(BaseModel):
    """Metadata for a stored document chunk"""
    chunk_id: str
    title: str
    source_document: str
    chunk_index: int
    total_chunks: int


class RetrievedChunk(BaseModel):
    """A chunk returned from similarity search"""
    text: str
    title: str
    score: float
    chunk_id: str
    source_document: str
