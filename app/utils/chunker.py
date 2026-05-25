"""
chunker.py
Document chunking utility.
Splits long documents into chunks of approximately 300–500 tokens (characters),
breaking on sentence boundaries where possible.
"""

import re
import logging

logger = logging.getLogger(__name__)

# Target chunk size in characters (roughly 300–500 tokens)
DEFAULT_CHUNK_SIZE = 400
# Overlap between chunks to preserve context
CHUNK_OVERLAP = 50


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into chunks of approximately chunk_size characters,
    breaking on sentence boundaries where possible.

    Args:
        text: The input text to chunk
        chunk_size: Target size for each chunk in characters
        overlap: Number of characters to overlap between chunks

    Returns:
        List of text chunks
    """
    if not text or not text.strip():
        return []

    text = text.strip()

    # If text is already short enough, return as single chunk
    if len(text) <= chunk_size:
        return [text]

    # Split into sentences using regex
    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        # If adding this sentence would exceed the limit
        if len(current_chunk) + len(sentence) + 1 > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())

                # Add overlap from the end of the last chunk
                if overlap > 0 and len(current_chunk) > overlap:
                    overlap_text = current_chunk[-overlap:]
                    # Try to start at a word boundary
                    space_idx = overlap_text.find(' ')
                    if space_idx != -1:
                        overlap_text = overlap_text[space_idx + 1:]
                    current_chunk = overlap_text + " " + sentence
                else:
                    current_chunk = sentence
            else:
                # Single sentence is longer than chunk_size - split by words
                current_chunk = sentence
        else:
            current_chunk += (" " if current_chunk else "") + sentence

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    logger.info(f"Split text ({len(text)} chars) into {len(chunks)} chunks")
    return chunks if chunks else [text]


def chunk_document(document: dict, chunk_size: int = DEFAULT_CHUNK_SIZE) -> list[dict]:
    """
    Chunk a single document and return list of chunk dicts with metadata.

    Args:
        document: Dict with 'title' and 'content' keys
        chunk_size: Target size for each chunk

    Returns:
        List of dicts with 'text', 'title', 'chunk_id', 'source_document',
        'chunk_index', 'total_chunks'
    """
    title = document.get("title", "Untitled")
    content = document.get("content", "")

    chunks = chunk_text(content, chunk_size)
    total = len(chunks)

    result = []
    for i, chunk_text_item in enumerate(chunks):
        chunk_id = f"{title.lower().replace(' ', '_')}__chunk_{i}"
        result.append({
            "text": chunk_text_item,
            "title": title,
            "chunk_id": chunk_id,
            "source_document": title,
            "chunk_index": i,
            "total_chunks": total,
        })

    return result
