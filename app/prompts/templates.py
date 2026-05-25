"""
templates.py
Prompt templates for the RAG assistant.
Contains the system prompt structure and context formatting.
"""


SYSTEM_PROMPT_TEMPLATE = """You are a helpful customer support assistant.

INSTRUCTIONS:
- Answer questions ONLY using the provided context below.
- If the context does not contain enough information to answer the question, say exactly:
  "I could not find enough information in the knowledge base to answer this question."
- Do NOT make up information or use knowledge outside the provided context.
- Be concise, friendly, and accurate.
- If the user greets you, respond warmly but remind them you can help with questions about the knowledge base.

--- CONTEXT ---
{context}

--- CONVERSATION HISTORY ---
{history}
"""


def build_context_string(retrieved_chunks: list[dict]) -> str:
    """
    Format retrieved chunks into a context string for the prompt.

    Args:
        retrieved_chunks: List of dicts with 'title', 'text', 'score' keys

    Returns:
        Formatted context string
    """
    if not retrieved_chunks:
        return "No relevant documents found."

    parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        score = chunk.get("score", 0)
        title = chunk.get("title", "Unknown")
        text = chunk.get("text", "")
        parts.append(
            f"[Source {i}: {title} (relevance: {score:.2f})]\n{text}"
        )

    return "\n\n".join(parts)


def build_history_string(history: list[dict]) -> str:
    """
    Format conversation history into a string for the prompt.

    Args:
        history: List of dicts with 'role' and 'content' keys

    Returns:
        Formatted history string
    """
    if not history:
        return "No previous messages."

    lines = []
    for msg in history:
        role_label = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role_label}: {msg['content']}")

    return "\n".join(lines)


def build_system_prompt(context: str, history: str) -> str:
    """
    Build the complete system prompt with context and history injected.

    Args:
        context: Formatted context string from retrieved chunks
        history: Formatted conversation history string

    Returns:
        Complete system prompt
    """
    return SYSTEM_PROMPT_TEMPLATE.format(
        context=context,
        history=history,
    )
