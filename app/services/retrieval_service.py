"""
retrieval_service.py
Implements cosine similarity search over the in-memory vector store.
Returns Top-K most relevant chunks above a similarity threshold.
"""

import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from app.vectorstore.store import get_all_chunks

logger = logging.getLogger(__name__)

# Configuration
SIMILARITY_THRESHOLD = 0.30  # Minimum score to include a chunk
TOP_K = 3                    # Number of top results to retrieve


def search(query_embedding: list[float], top_k: int = TOP_K) -> list[dict]:
    """
    Search the vector store for the most relevant chunks using cosine similarity.

    Args:
        query_embedding: The embedding vector for the user query
        top_k: Maximum number of results to return

    Returns:
        List of dicts (up to top_k), each containing:
            - text: str (chunk content)
            - title: str (document title)
            - score: float (cosine similarity score)
            - chunk_id: str
            - source_document: str
        Only results above SIMILARITY_THRESHOLD are returned.
    """
    chunks = get_all_chunks()
    if not chunks:
        logger.warning("[Retrieval] No chunks in store. Returning empty results.")
        return []

    # Convert to numpy arrays
    query_vec = np.array(query_embedding).reshape(1, -1)
    doc_vecs = np.array([c["embedding"] for c in chunks])

    # Compute cosine similarity between query and all document vectors
    scores = cosine_similarity(query_vec, doc_vecs)[0]  # shape: (n_chunks,)

    # Pair each chunk with its score and sort descending
    ranked = sorted(
        [
            {
                "text": chunks[i]["text"],
                "title": chunks[i]["title"],
                "score": float(scores[i]),
                "chunk_id": chunks[i].get("chunk_id", f"chunk_{i}"),
                "source_document": chunks[i].get("source_document", chunks[i]["title"]),
            }
            for i in range(len(chunks))
        ],
        key=lambda x: x["score"],
        reverse=True,
    )

    # Filter by threshold and take top_k
    results = [r for r in ranked if r["score"] >= SIMILARITY_THRESHOLD][:top_k]

    # Log similarity scores for debugging/validation
    for r in results:
        logger.info(
            f"[Retrieval] chunk_id={r['chunk_id']} | "
            f"title='{r['title']}' | score={r['score']:.4f}"
        )

    if not results:
        if ranked:
            logger.info(
                f"[Retrieval] No chunks above threshold ({SIMILARITY_THRESHOLD}). "
                f"Best score was {ranked[0]['score']:.4f}"
            )
        else:
            logger.info("[Retrieval] No chunks in store.")

    return results


def best_score(results: list[dict]) -> float:
    """Return the highest similarity score from results, or 0 if empty."""
    if not results:
        return 0.0
    return results[0]["score"]
