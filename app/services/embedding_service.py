"""
embedding_service.py
Generates text embeddings using all-MiniLM-L6-v2 (384-dim).

Auto-detects the best available backend:
1. sentence-transformers (PyTorch) — for local dev
2. fastembed (ONNX Runtime) — lightweight, for deployment

Both backends run locally on the server (no internet connection required at query time).
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384
_mode = None
_model = None


def _init():
    """Detect and initialize the best available embedding backend."""
    global _mode, _model
    if _mode is not None:
        return

    # Try 1: sentence-transformers (full PyTorch, best for local dev)
    try:
        from sentence_transformers import SentenceTransformer
        logger.info("[Embeddings] Loading sentence-transformers model...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        _mode = "sentence-transformers"
        logger.info("[Embeddings] Ready (sentence-transformers, 384-dim)")
        return
    except ImportError:
        logger.info("[Embeddings] sentence-transformers not found, trying fastembed...")

    # Try 2: fastembed (ONNX Runtime, lightweight for deployment)
    try:
        from fastembed import TextEmbedding
        logger.info("[Embeddings] Loading fastembed ONNX model...")
        # This will download the model to cache on the first run (using requests/urllib)
        _model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
        _mode = "fastembed"
        logger.info("[Embeddings] Ready (fastembed ONNX, 384-dim)")
        return
    except ImportError:
        logger.error("[Embeddings] No embedding backend available!")
        raise RuntimeError(
            "No embedding backend found. Install either "
            "'sentence-transformers' or 'fastembed'."
        )


def _embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate normalized embeddings using the active backend."""
    _init()

    if _mode == "sentence-transformers":
        vectors = _model.encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 3)
        return [v.tolist() for v in vectors]

    elif _mode == "fastembed":
        raw = list(_model.embed(texts))
        results = []
        for vec in raw:
            arr = np.array(vec)
            # Normalize vector
            norm = np.linalg.norm(arr)
            if norm > 0:
                arr = arr / norm
            results.append(arr.tolist())
        return results


def generate_embedding(text: str) -> list[float]:
    """Convert a single text into a 384-dim normalized embedding vector."""
    return _embed_texts([text])[0]


def generate_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of texts."""
    _init()
    logger.info(f"[Embeddings] Generating {len(texts)} embeddings ({_mode})...")
    result = _embed_texts(texts)
    logger.info(f"[Embeddings] Done. {len(result)} embeddings generated.")
    return result
