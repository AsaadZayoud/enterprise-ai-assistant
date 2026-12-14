import uuid

from dotenv import load_dotenv
from google import genai
from backend.app.core.config import settings
from backend.app.prompts.prompt_manager import load_prompt
from langfuse import get_client, observe
import os
from google.genai import types
from typing import AsyncGenerator


load_dotenv()

_client = None

# Stable production model
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")


def get_llm_client():
    """
    Lazy loading: Initialize the Gemini client only when needed.
    """
    global _client
    if _client is None:
        _client = genai.Client(
            api_key=settings.GEMINI_API_KEY,
            http_options=types.HttpOptions(
                timeout=60_000,
                retry_options=types.HttpRetryOptions(
                    attempts=5,
                    initial_delay=1.0,
                    max_delay=30.0,
                    http_status_codes=[408, 429, 500, 502, 503, 504],
                ),
            ),
        )
    return _client


@observe(name="Rewrite Query", as_type="generation")
def rewrite_query_with_history(
    query: str, history: list[dict], *, organization_id: uuid.UUID
) -> str:
    """
    Rewrites the latest query as standalone using the chat history.
    """
    get_client().update_current_generation(
        metadata={"organization_id": str(organization_id)}
    )
    if not history:
        return query

    # Format history into a clean string
    history_str = ""
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    # Load prompt from file version 1
    prompt = load_prompt(
        "query_rewriter_v1.txt", history_str=history_str, query=query
    )
    client = get_llm_client()
    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        ),
    )
    return response.text.strip()


@observe(name="Generate Answer", as_type="generation")
def generate_answer_with_history_and_citations(
    query: str,
    retrieved_chunks: list[dict],
    history: list[dict],
    *,
    organization_id: uuid.UUID,
) -> str:
    """
    Generate an answer using chat history and retrieved context.
    """
    context_blocks = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        doc_text = item["document"]
        filename = item["metadata"].get("filename", "Unknown File")
        chunk_idx = item["metadata"].get("chunk_index", "N/A")

        block = (
            f"[Doc {idx} | File: {filename} | Chunk: {chunk_idx}]\n{doc_text}"
        )
        context_blocks.append(block)

    formatted_context = "\n\n".join(context_blocks)

    # Format history using English role labels for LLM clarity
    history_str = ""
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    # Load prompt from file version 1
    prompt = load_prompt(
        "rag_v1.txt",
        history_str=history_str,
        formatted_context=formatted_context,
        query=query,
    )
    client = get_llm_client()
    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        ),
    )
    answer = response.text if response.text else ""

    # Extract Token Usage for Langfuse
    usage_data = {}
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        usage_data = {
            "input": getattr(response.usage_metadata, "prompt_token_count", 0),
            "output": getattr(
                response.usage_metadata, "candidates_token_count", 0
            ),
            "total": getattr(response.usage_metadata, "total_token_count", 0),
        }

    # Record Generation observation metrics in Langfuse
    get_client().update_current_generation(
        model=DEFAULT_MODEL,
        input={
            "query": query,
            "chunks_count": len(retrieved_chunks),
            "history_len": len(history),
        },
        output=answer,
        usage_details=usage_data,
        metadata={"organization_id": str(organization_id)},
    )

    return answer


@observe(name="Stream Answer", as_type="generation")
async def stream_answer_with_history_and_citations(
    query: str,
    retrieved_chunks: list[dict],
    history: list[dict],
    *,
    organization_id: uuid.UUID,
) -> AsyncGenerator[str, None]:
    """
    Generate an async streaming answer using chat history and retrieved context.
    """
    context_blocks = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        doc_text = item["document"]
        filename = item["metadata"].get("filename", "Unknown File")
        chunk_idx = item["metadata"].get("chunk_index", "N/A")

        block = (
            f"[Doc {idx} | File: {filename} | Chunk: {chunk_idx}]\n{doc_text}"
        )
        context_blocks.append(block)

    formatted_context = "\n\n".join(context_blocks)

    history_str = ""
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    prompt = load_prompt(
        "rag_v1.txt",
        history_str=history_str,
        formatted_context=formatted_context,
        query=query,
    )

    client = get_llm_client()

    try:
        # Use client.aio for non-blocking asynchronous streaming
        response_stream = await client.aio.models.generate_content_stream(
            model=DEFAULT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True
                ),
            ),
        )

        full_response = ""
        async for chunk in response_stream:
            if chunk.text:
                full_response += chunk.text
                yield chunk.text

        # Record generation metrics in Langfuse after streaming completes
        get_client().update_current_generation(
            model=DEFAULT_MODEL,
            input={
                "query": query,
                "chunks_count": len(retrieved_chunks),
                "history_len": len(history),
            },
            output=full_response,
            metadata={"organization_id": str(organization_id)},
        )

    except Exception as e:
        error_msg = f"\n[Streaming Error: {str(e)}]"
        yield error_msg
