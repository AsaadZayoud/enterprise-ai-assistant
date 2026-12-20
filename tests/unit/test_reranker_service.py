from unittest.mock import MagicMock, patch

from backend.app.services.reranker_service import rerank_documents


def test_rerank_documents_empty():
    assert rerank_documents("query", []) == []


@patch("backend.app.services.reranker_service.get_ranker")
def test_rerank_documents(mock_get_ranker):
    ranker = MagicMock()
    ranker.rerank.return_value = [
        {
            "text": "second passage",
            "metadata": {"filename": "second.pdf"},
            "score": 0.91,
        },
        {
            "text": "first passage",
            "metadata": {"filename": "first.pdf"},
            "score": 0.75,
        },
    ]
    mock_get_ranker.return_value = ranker

    result = rerank_documents(
        "query",
        [
            {"document": "first passage", "metadata": {"filename": "first.pdf"}},
            {"document": "second passage", "metadata": {"filename": "second.pdf"}},
        ],
        top_n=1,
    )

    assert result == [
        {
            "document": "second passage",
            "metadata": {"filename": "second.pdf"},
            "rerank_score": 0.91,
        }
    ]
