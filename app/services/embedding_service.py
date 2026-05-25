"""
embedding_service.py
Generates text embeddings using all-MiniLM-L6-v2 (384-dim).

Strategy:
- LOCAL mode: Uses sentence-transformers (fast, no internet needed)
- API mode: Uses HuggingFace Inference API (lightweight, for deployment)
Automatically picks the best option based on available packages.
"""

import logging
import time
import numpy as np

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384
_mode = None  # 'local' or 'api'
_local_model = None


def _init_mode():
    """Detect whether to use local model or API."""
    global _mode
    if _mode is not None:
        return

    try:
        from sentence_transformers import SentenceTransformer
        _mode = "local"
        logger.info("[Embeddings] Using LOCAL mode (sentence-transformers)")
    except ImportError:
        _mode = "api"
        logger.info("[Embeddings] Using API mode (HuggingFace Inference API)")


# ─── Local Mode ──────────────────────────────────────────────────────────────

def _get_local_model():
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("[Embeddings] Loading model: all-MiniLM-L6-v2...")
        _local_model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("[Embeddings] Model loaded.")
    return _local_model


def _local_embed(texts: list[str]) -> list[list[float]]:
    model = _get_local_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 3)
    return [v.tolist() for v in vectors]


# ─── API Mode ────────────────────────────────────────────────────────────────

HF_API_URL = "https://api-inference.huggingface.co/pipeline/feature-extraction/sentence-transformers/all-MiniLM-L6-v2"
MAX_RETRIES = 3
RETRY_DELAY = 2


def _api_embed(texts: list[str]) -> list[list[float]]:
    import httpx

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with httpx.Client(timeout=30) as client:
                response = client.post(
                    HF_API_URL,
                    json={"inputs": texts, "options": {"wait_for_model": True}},
                )

            if response.status_code == 503:
                logger.info(f"[Embeddings] Model loading on HF... retry {attempt}/{MAX_RETRIES}")
                time.sleep(RETRY_DELAY * attempt * 2)
                continue

            if response.status_code != 200:
                logger.error(f"[Embeddings] API error {response.status_code}: {response.text[:200]}")
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY * attempt)
                    continue
                raise RuntimeError(f"HF API error: {response.status_code}")

            data = response.json()
            vectors = []
            for item in data:
                arr = np.array(item)
                if arr.ndim == 2:
                    vec = arr.mean(axis=0)
                else:
                    vec = arr
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                vectors.append(vec.tolist())
            return vectors

        except httpx.ConnectError:
            logger.error(f"[Embeddings] Connection failed. Retry {attempt}/{MAX_RETRIES}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)
                continue
            raise
        except httpx.TimeoutException:
            logger.warning(f"[Embeddings] Timeout. Retry {attempt}/{MAX_RETRIES}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)
                continue
            raise

    raise RuntimeError("Failed to generate embeddings after all retries")


# ─── Public API ───────────────────────────────────────────────────────────────

def generate_embedding(text: str) -> list[float]:
    """Convert a single text into a 384-dim normalized embedding vector."""
    _init_mode()
    if _mode == "local":
        return _local_embed([text])[0]
    return _api_embed([text])[0]


def generate_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of texts."""
    _init_mode()
    logger.info(f"[Embeddings] Generating {len(texts)} embeddings ({_mode} mode)...")

    if _mode == "local":
        result = _local_embed(texts)
    else:
        # Process in small batches for the free API
        result = []
        batch_size = 5
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            result.extend(_api_embed(batch))
            if i + batch_size < len(texts):
                time.sleep(0.5)

    logger.info(f"[Embeddings] Done. Generated {len(result)} embeddings.")
    return result
