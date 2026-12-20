import uuid
from unittest.mock import patch

import pytest

from backend.app.services.hybrid_retrieval import (
    HybridRetrievalService,
    search_relevant_chunks_safe,
)


def test_reciprocal_rank_fusion_merges_and_ranks_documents():
    service = HybridRetrievalService(k_rrf=60)
    result = service._reciprocal_rank_fusion(
        [
            {"id": "a", "text": "A"},
            {"id": "b", "text": "B"},
        ],
        [
            {"id": "b", "text": "B"},
            {"id": "c", "text": "C"},
        ],
        top_k=3,
    )

    assert [item["id"] for item in result] == ["b", "a", "c"]
    assert all("rrf_score" in item for item in result)


@pytest.mark.asyncio
@patch("backend.app.services.hybrid_retrieval.search_relevant_chunks_safe")
async def test_hybrid_search_passes_metadata_filters(mock_dense):
    mock_dense.return_value = [{"id": "chunk-a", "text": "enterprise rag"}]
    corpus = [
        {"id": "chunk-a", "text": "enterprise rag", "metadata": {"filename": "a.pdf"}},
        {"id": "chunk-b", "text": "other content", "metadata": {"filename": "b.pdf"}},
    ]
    service = HybridRetrievalService()

    result = await service.search(
        organization_id=uuid.uuid4(),
        query="enterprise",
        all_documents_corpus=corpus,
        top_k=2,
        filename="a.pdf",
        category="technology",
    )

    assert result
    kwargs = mock_dense.call_args.kwargs
    assert kwargs["filename"] == "a.pdf"
    assert kwargs["category"] == "technology"


@patch("backend.app.services.hybrid_retrieval.search_documents")
@patch("backend.app.services.hybrid_retrieval.generate_embeddings")
def test_dense_search_passes_metadata_filters(mock_embeddings, mock_search):
    mock_embeddings.return_value = [[0.1, 0.2]]
    mock_search.return_value = {
        "documents": [["filtered document"]],
        "metadatas": [[{"filename": "a.pdf", "category": "technology"}]],
        "ids": [["chunk-a"]],
    }

    result = search_relevant_chunks_safe(
        uuid.uuid4(),
        "enterprise",
        top_k=4,
        filename="a.pdf",
        category="technology",
    )

    assert result[0]["id"] == "chunk-a"
    assert mock_search.call_args.kwargs["where_filter"] == {
        "filename": "a.pdf",
        "category": "technology",
    }
