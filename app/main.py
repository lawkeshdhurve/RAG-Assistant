"""
main.py
FastAPI application entry point.
Handles:
- Document ingestion at startup (load → chunk → embed → store)
- CORS middleware
- Static file serving for the frontend
- Application lifespan management
"""

import json
import os
import sys
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from app.services.embedding_service import generate_embeddings_batch
from app.vectorstore.store import add_chunk, chunk_count
from app.utils.chunker import chunk_document
from app.routes.chat import router as chat_router

# ─── Logging Setup ────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Resolve paths ────────────────────────────────────────────────────────────

# Project root = parent of app/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
DOCS_PATH = os.path.join(PROJECT_ROOT, "docs.json")


# ─── Document Ingestion ──────────────────────────────────────────────────────

def ingest_documents():
    """
    Load docs.json, chunk each document, generate embeddings, store in vector store.
    """
    if not os.path.exists(DOCS_PATH):
        logger.error(f"[Ingestion] docs.json not found at {DOCS_PATH}")
        return

    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)

    logger.info(f"[Ingestion] Loaded {len(documents)} documents from docs.json")

    # Chunk all documents with metadata
    all_chunks = []
    for doc in documents:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)

    logger.info(f"[Ingestion] Created {len(all_chunks)} chunks from {len(documents)} documents")

    # Generate embeddings in batch
    texts = [c["text"] for c in all_chunks]
    logger.info(f"[Ingestion] Generating embeddings for {len(texts)} chunks...")
    embeddings = generate_embeddings_batch(texts)

    # Store chunks with embeddings and metadata
    for chunk_data, embedding in zip(all_chunks, embeddings):
        add_chunk(
            text=chunk_data["text"],
            embedding=embedding,
            title=chunk_data["title"],
            chunk_id=chunk_data["chunk_id"],
            source_document=chunk_data["source_document"],
            chunk_index=chunk_data["chunk_index"],
            total_chunks=chunk_data["total_chunks"],
        )

    logger.info(f"[Ingestion] Done. {chunk_count()} chunks stored in vector store.")


# ─── App Lifespan ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run document ingestion on startup."""
    logger.info("=" * 60)
    logger.info("  RAG Chat Assistant — Starting Up")
    logger.info("=" * 60)
    ingest_documents()
    logger.info("=" * 60)
    logger.info("  Server ready! Open http://localhost:8000")
    logger.info("=" * 60)
    yield


# ─── FastAPI Application ─────────────────────────────────────────────────────

app = FastAPI(
    title="RAG Chat Assistant",
    description=(
        "A GenAI-powered chat assistant that answers user questions using "
        "Retrieval-Augmented Generation (RAG)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(chat_router)


# ─── Error Handlers ───────────────────────────────────────────────────────────

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return structured error for validation failures (422)."""
    errors = exc.errors()
    if errors:
        # Get the first error message
        msg = errors[0].get("msg", "Validation error")
        field = errors[0].get("loc", ["", ""])[-1]
        message = f"{field}: {msg}" if field else msg
    else:
        message = "Invalid request. Check required fields: sessionId, message"
    return JSONResponse(status_code=422, content={"error": message})


# ─── Frontend Serving ─────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the chat UI."""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "RAG Assistant API is running. Visit /docs for the API reference."}


# Mount static files for CSS/JS
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
    logger.info(f"[Static] Serving frontend from {FRONTEND_DIR}")
else:
    logger.warning(f"[Static] Frontend directory not found at {FRONTEND_DIR}")


# ─── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
