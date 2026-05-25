"""
llm_service.py
Handles communication with the Groq API (free tier).
Set GROQ_API_KEY in your .env file.
Get a free key at: https://console.groq.com/keys

Features:
- Uses Llama 3.3 70B model (free, fast via Groq)
- Temperature 0.2 for factual, consistent responses
- Automatic retry with backoff for rate limits
- Handles API failures, timeouts, invalid keys
- Logs token usage
"""

import os
import time
import logging
import httpx
from dotenv import load_dotenv
from app.prompts.templates import (
    build_context_string,
    build_history_string,
    build_system_prompt,
)

load_dotenv()
logger = logging.getLogger(__name__)

# Configuration
API_KEY = os.getenv("GROQ_API_KEY", "")
API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 512
TEMPERATURE = 0.2
TIMEOUT_SECONDS = 30
MAX_RETRIES = 3
RETRY_DELAY = 3  # seconds between retries


def call_llm(context: str, history: list[dict], question: str) -> dict:
    """
    Send prompt to Groq API and return the response text + token usage.
    Includes automatic retry with backoff for rate limit errors (429).

    Args:
        context: Formatted context string from RAG retrieval
        history: Conversation history as list of role/content dicts
        question: Current user question

    Returns:
        {
            "reply": str | None,
            "tokens_used": int,
            "error": str | None
        }
    """
    if not API_KEY or API_KEY == "your_groq_api_key_here":
        return {
            "reply": None,
            "tokens_used": 0,
            "error": "GROQ_API_KEY is not set. Add it to your .env file. Get a free key at https://console.groq.com/keys",
        }

    # Build the system prompt using templates
    history_text = build_history_string(history)
    system_prompt = build_system_prompt(context, history_text)

    # Build payload (OpenAI-compatible format)
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    # Retry loop for rate limits
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
                response = client.post(API_URL, json=payload, headers=headers)

            # Handle specific error codes
            if response.status_code == 401:
                logger.error("[LLM] Invalid API key (401)")
                return {"reply": None, "tokens_used": 0, "error": "Invalid API key. Check your GROQ_API_KEY."}

            if response.status_code == 429:
                error_body = response.text[:300]
                logger.warning(f"[LLM] Rate limited (429): {error_body}")
                if attempt < MAX_RETRIES:
                    wait = RETRY_DELAY * attempt
                    logger.warning(f"[LLM] Retry {attempt}/{MAX_RETRIES} in {wait}s...")
                    time.sleep(wait)
                    continue
                else:
                    return {
                        "reply": None,
                        "tokens_used": 0,
                        "error": "Rate limit exceeded. Please wait a moment and try again.",
                    }

            if response.status_code != 200:
                logger.error(f"[LLM] API error {response.status_code}: {response.text[:300]}")
                return {
                    "reply": None,
                    "tokens_used": 0,
                    "error": f"API error {response.status_code}: {response.text[:200]}",
                }

            data = response.json()

            # Extract reply text
            choices = data.get("choices", [])
            if not choices:
                return {"reply": None, "tokens_used": 0, "error": "No response from LLM."}

            reply = choices[0]["message"]["content"]

            # Extract and log token usage
            usage = data.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens", 0)
            output_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", prompt_tokens + output_tokens)

            logger.info(
                f"[LLM] Token usage — prompt: {prompt_tokens}, "
                f"output: {output_tokens}, total: {total_tokens}"
            )

            return {"reply": reply, "tokens_used": total_tokens, "error": None}

        except httpx.TimeoutException:
            logger.error(f"[LLM] Request timed out after {TIMEOUT_SECONDS}s")
            return {
                "reply": None,
                "tokens_used": 0,
                "error": "Request timed out. Please try again.",
            }
        except httpx.ConnectError:
            logger.error("[LLM] Connection failed — cannot reach API")
            return {
                "reply": None,
                "tokens_used": 0,
                "error": "Could not connect to LLM API. Check your internet connection.",
            }
        except Exception as e:
            logger.error(f"[LLM] Unexpected error: {str(e)}")
            return {
                "reply": None,
                "tokens_used": 0,
                "error": f"Unexpected error: {str(e)}",
            }

    return {"reply": None, "tokens_used": 0, "error": "Failed after all retries."}
