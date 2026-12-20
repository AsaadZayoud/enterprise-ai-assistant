import uuid
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from backend.app.services.embedding_service import generate_embeddings
from backend.app.services.vector_db import search_documents


class HybridRetrievalService:
    def __init__(self, k_rrf: int = 60):
        self.k_rrf = k_rrf

    def _reciprocal_rank_fusion(
        self,
        vector_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Merge vector and keyword search results using Reciprocal Rank Fusion
        (RRF) algorithm.
        """
        rrf_scores: Dict[str, float] = {}
        document_map: Dict[str, Dict[str, Any]] = {}

        # 1. Calculate Vector Search scores
        for rank, doc in enumerate(vector_results, start=1):
            doc_id = doc.get("id") or doc.get("chunk_id")
            if not doc_id:
                continue
            document_map[doc_id] = dict(doc)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (
                1.0 / (self.k_rrf + rank)
            )

        # 2. Calculate Keyword Search scores (BM25)
        for rank, doc in enumerate(keyword_results, start=1):
            doc_id = doc.get("id") or doc.get("chunk_id")
            if not doc_id:
                continue
            if doc_id not in document_map:
                document_map[doc_id] = dict(doc)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (
                1.0 / (self.k_rrf + rank)
            )

        # 3. Sort documents descending by total RRF score
        sorted_docs = sorted(
            rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True
        )

        final_results: List[Dict[str, Any]] = []
        for doc_id in sorted_docs[:top_k]:
            doc = document_map[doc_id]
            doc["rrf_score"] = rrf_scores[doc_id]
            final_results.append(doc)

        return final_results

    async def search(
        self,
        organization_id: uuid.UUID,
        query: str,
        all_documents_corpus: List[Dict[str, Any]],
        top_k: int = 5,
        filename: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform tenant-scoped hybrid search with Vector Search (Dense) and BM25 (Sparse).
        """
        # A) Dense Retrieval (Vector Search via tenant-scoped ChromaDB)
        vector_results = search_relevant_chunks_safe(
            organization_id=organization_id,
            query=query,
            top_k=top_k * 2,
            filename=filename,
            category=category,
        )

        # B) Sparse Retrieval (BM25 Keyword Search over tenant corpus)
        keyword_results: List[Dict[str, Any]] = []
        if all_documents_corpus:
            tokenized_corpus = [
                doc["text"].lower().split(" ") for doc in all_documents_corpus
            ]
            bm25 = BM25Okapi(tokenized_corpus)
            tokenized_query = query.lower().split(" ")
            bm25_scores = bm25.get_scores(tokenized_query)
            top_bm25_indices = sorted(
                range(len(bm25_scores)),
                key=lambda i: bm25_scores[i],
                reverse=True,
            )[: top_k * 2]
            keyword_results = [
                all_documents_corpus[i]
                for i in top_bm25_indices
                if bm25_scores[i] > 0
            ]

        # C) Merge results via RRF
        hybrid_results = self._reciprocal_rank_fusion(
            vector_results, keyword_results, top_k
        )

        return hybrid_results


def search_relevant_chunks_safe(
    organization_id: uuid.UUID,
    query: str,
    top_k: int = 5,
    filename: Optional[str] = None,
    category: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Helper function to safely call tenant-scoped vector DB search.
    """
    try:
        # 1. Generate query embedding
        query_embedding = generate_embeddings(
            [query], organization_id=organization_id
        )[0]
        # 2. Query tenant-scoped ChromaDB collection
        where_filter: dict[str, Any] = {}
        if filename:
            where_filter["filename"] = filename
        if category:
            where_filter["category"] = category

        results = search_documents(
            organization_id=organization_id,
            query_embedding=query_embedding,
            n_results=top_k,
            where_filter=where_filter or None,
        )

        formatted_results: List[Dict[str, Any]] = []
        if results.get("documents") and results["documents"][0]:
            for doc, meta, doc_id in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["ids"][0],
            ):
                formatted_results.append(
                    {"id": doc_id, "text": doc, "metadata": meta}
                )
        return formatted_results
    except Exception as e:
        print(f"Error during vector search in hybrid service: {e}")
        return []