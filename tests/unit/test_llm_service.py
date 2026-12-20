# tests/unit/test_llm_service.py

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch, MagicMock
from google.genai import types
from backend.app.services.llm_service import (
    generate_answer_with_history_and_citations,
    get_llm_client,
    rewrite_query_with_history,
    stream_answer_with_history_and_citations,
)


@patch("backend.app.services.llm_service._client", None)
@patch("backend.app.services.llm_service.genai.Client")
def test_get_llm_client_configures_retries(mock_client):
    """Test Gemini client retries temporary provider errors."""
    get_llm_client()

    options = mock_client.call_args.kwargs["http_options"]
    assert isinstance(options, types.HttpOptions)
    assert options.timeout == 60_000
    assert options.retry_options.attempts == 5
    assert options.retry_options.http_status_codes == [408, 429, 500, 502, 503, 504]

@patch("backend.app.services.llm_service.get_client")
@patch("backend.app.services.llm_service.get_llm_client")
@patch("backend.app.services.llm_service.load_prompt")
def test_rewrite_query_with_history(
    mock_load_prompt, mock_get_llm_client, mock_get_client
):
    """Test rewriting query logic without calling real Gemini API."""
    # 1. Arrange
    mock_load_prompt.return_value = "Fake Prompt Data"
    
    fake_response = MagicMock()
    fake_response.text = "   Standalone Query   "
    
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = fake_response
    mock_get_llm_client.return_value = fake_client

    history = [{"role": "user", "content": "Hello"}]
    
    # 2. Act
    organization_id = uuid.uuid4()
    result = rewrite_query_with_history(
        query="What next?", history=history, organization_id=organization_id
    )

    # 3. Assert
    assert result == "Standalone Query"  # Ensures .strip() worked
    fake_client.models.generate_content.assert_called_once()
    _, kwargs = fake_client.models.generate_content.call_args
    assert kwargs["model"] == "gemini-3.6-flash"
    assert kwargs["contents"] == "Fake Prompt Data"
    assert isinstance(kwargs["config"], types.GenerateContentConfig)
    mock_get_client.return_value.update_current_generation.assert_called_once_with(
        metadata={"organization_id": str(organization_id)}
    )

@patch("backend.app.services.llm_service.get_client")
@patch("backend.app.services.llm_service.get_llm_client")
@patch("backend.app.services.llm_service.load_prompt")
def test_generate_answer(mock_load_prompt, mock_get_llm_client, mock_get_client):
    """Test generating a final RAG answer using mocked context and LLM."""
    # 1. Arrange
    mock_load_prompt.return_value = "Fake RAG Prompt"
    
    fake_response = MagicMock()
    fake_response.text = "The answer is FastAPI."
    
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = fake_response
    mock_get_llm_client.return_value = fake_client

    chunks = [{"document": "FastAPI is great.", "metadata": {"filename": "doc1.pdf", "chunk_index": 0}}]
    history = []

    # 2. Act
    organization_id = uuid.uuid4()
    result = generate_answer_with_history_and_citations(
        query="What is FastAPI?",
        retrieved_chunks=chunks,
        history=history,
        organization_id=organization_id,
    )

    # 3. Assert
    assert result == "The answer is FastAPI."
    mock_load_prompt.assert_called_once()
    fake_client.models.generate_content.assert_called_once()
    assert (
        mock_get_client.return_value.update_current_generation.call_args.kwargs[
            "metadata"
        ]
        == {"organization_id": str(organization_id)}
    )


@patch("backend.app.services.llm_service.get_client")
@patch("backend.app.services.llm_service.get_llm_client")
@patch("backend.app.services.llm_service.load_prompt")
async def test_stream_answer(
    mock_load_prompt, mock_get_llm_client, mock_get_client
):
    mock_load_prompt.return_value = "Streaming prompt"

    async def stream_chunks():
        yield SimpleNamespace(text="Hello ")
        yield SimpleNamespace(text="world")

    fake_client = MagicMock()
    fake_client.aio.models.generate_content_stream = AsyncMock(
        return_value=stream_chunks()
    )
    mock_get_llm_client.return_value = fake_client

    chunks = [
        {
            "document": "Streaming context",
            "metadata": {"filename": "stream.pdf", "chunk_index": 0},
        }
    ]
    organization_id = uuid.uuid4()
    output = []
    async for piece in stream_answer_with_history_and_citations(
        query="Stream an answer",
        retrieved_chunks=chunks,
        history=[],
        organization_id=organization_id,
    ):
        output.append(piece)

    assert "".join(output) == "Hello world"
    mock_get_client.return_value.update_current_generation.assert_called_once()