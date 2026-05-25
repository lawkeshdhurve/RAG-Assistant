"""
store.py
In-memory vector store for document chunks, embeddings, and session history.
Stores chunk metadata (document title, chunk_id, source_document).
Also manages session-based conversation history with configurable limits.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Vector Store ────────────────────────────────────────────────────────────
# Each entry:
# {
#   "text": str,
#   "embedding": list[float],
#   "title": str,
#   "chunk_id": str,
#   "source_document": str,
#   "chunk_index": int,
#   "total_chunks": int
# }

_vector_store: list[dict] = []


def add_chunk(
    text: str,
    embedding: list[float],
    title: str = "",
    chunk_id: str = "",
    source_document: str = "",
    chunk_index: int = 0,
    total_chunks: int = 1,
) -> None:
    """Add a document chunk with its embedding and metadata to the store."""
    _vector_store.append({
        "text": text,
        "embedding": embedding,
        "title": title,
        "chunk_id": chunk_id,
        "source_document": source_document,
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
    })


def get_all_chunks() -> list[dict]:
    """Return all stored chunks."""
    return _vector_store


def chunk_count() -> int:
    """Return the number of stored chunks."""
    return len(_vector_store)


def clear_store() -> None:
    """Remove all chunks from the store."""
    _vector_store.clear()
    logger.info("[VectorStore] Store cleared.")


# ─── Conversation History ─────────────────────────────────────────────────────
# session_id → list of {"role": "user"/"assistant", "content": str}

_sessions: dict[str, list[dict]] = {}

MAX_HISTORY_PAIRS = 5  # Keep last N user+assistant pairs (5 pairs = 10 messages)


def get_history(session_id: str) -> list[dict]:
    """Return conversation history for a session (last N pairs)."""
    return _sessions.get(session_id, [])


def add_message(session_id: str, role: str, content: str) -> None:
    """
    Append a message to a session's history and trim to max pairs.

    Args:
        session_id: Unique session identifier
        role: Either 'user' or 'assistant'
        content: Message text
    """
    if session_id not in _sessions:
        _sessions[session_id] = []
    _sessions[session_id].append({"role": role, "content": content})

    # Keep only last MAX_HISTORY_PAIRS pairs (2 messages per pair)
    max_messages = MAX_HISTORY_PAIRS * 2
    if len(_sessions[session_id]) > max_messages:
        _sessions[session_id] = _sessions[session_id][-max_messages:]


def clear_session(session_id: str) -> None:
    """Remove all history for a session."""
    removed = _sessions.pop(session_id, None)
    if removed:
        logger.info(f"[History] Cleared session: {session_id}")


def list_sessions() -> list[str]:
    """Return all active session IDs."""
    return list(_sessions.keys())
