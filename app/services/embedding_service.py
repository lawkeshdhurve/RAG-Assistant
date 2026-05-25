"""
embedding_service.py
Handles generation of text embeddings using sentence-transformers.
Uses the all-MiniLM-L6-v2 model – runs fully locally, no API key required.
Produces 384-dimensional normalized embedding vectors.
"""

import logging
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Lazy-load the model (downloads on first run, cached after)
_model = None

# Model configuration
MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def get_model() -> SentenceTransformer:
    """Load and cache the embedding model (singleton pattern)."""
    global _model
    if _model is None:
        logger.info(f"[Embeddings] Loading model: {MODEL_NAME}...")
        _model = SentenceTransformer(MODEL_NAME)
        logger.info(f"[Embeddings] Model loaded. Dimension: {EMBEDDING_DIM}")
    return _model


def generate_embedding(text: str) -> list[float]:
    """
    Convert a single text string into a normalized embedding vector.

    Args:
        text: Input text to embed

    Returns:
        List of floats (384-dimensional vector)
    """
    model = get_model()
    vector = model.encode(text, normalize_embeddings=True)
    return vector.tolist()


def generate_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of texts in one batch (faster than
    calling generate_embedding() in a loop).

    Args:
        texts: List of input texts

    Returns:
        List of embedding vectors
    """
    model = get_model()
    logger.info(f"[Embeddings] Generating batch embeddings for {len(texts)} texts...")
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    logger.info(f"[Embeddings] Batch embedding complete.")
    return [v.tolist() for v in vectors]
