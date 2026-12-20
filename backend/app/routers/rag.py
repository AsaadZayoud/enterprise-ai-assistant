import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import StreamingResponse
from google import genai
from langfuse import get_client, observe
from pydantic import BaseModel

from backend.app.core.logging import get_logger
from backend.app.core.security import get_current_user
from backend.app.models.db_models import User
from backend.app.services.embedding_service import generate_embeddings
from backend.app.services.eval_service import evaluate_rag_trace_background
from backend.app.services.guardrails_service import GuardrailsService
from backend.app.services.hybrid_retrieval import HybridRetrievalService
from backend.app.services.llm_service import (
    generate_answer_with_history_and_citations,
    rewrite_query_with_history,
    stream_answer_with_history_and_citations,
)
from backend.app.services.reranker_service import rerank_documents
from backend.app.services.vector_db import (
    add_documents_to_db,
    get_org_collection,
    search_documents,
)

router = APIRouter(prefix="/rag", tags=["RAG & Search"])
logger = get_logger(__name__)


class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5


class SearchResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]


def get_all_stored_chunks(organization_id: uuid.UUID) -> List[Dict[str, Any]]:
    """Retrieve stored chunks only from the current organization's ChromaDB collection."""
    try:
        org_collection = get_org_collection(organization_id)
        data = org_collection.get(include=["documents", "metadatas"])
        ids = data.get("ids", [])
        documents = data.get("documents", [])
        metadatas = data.get("metadatas", [])

        corpus: List[Dict[str, Any]] = []
        for i in range(len(ids)):
            corpus.append({
                "id": ids[i],
                "text": documents[i],
                "metadata": metadatas[i] if metadatas and i < len(metadatas) else {},
            })
        return corpus
    except Exception as e:
        logger.error(
            "failed_to_retrieve_chunks",
            organization_id=str(organization_id),
            error=str(e),
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=f"Error retrieving stored chunks: {str(e)}")


class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatQueryRequest(BaseModel):
    query: str
    history: Optional[List[Message]] = []
    filename: Optional[str] = None  # Filter by specific file within the organization
    category: Optional[str] = None  # Filter by specific department/category
    n_results: int = 10  # Retrieve a larger initial candidate pool for reranking


class ChunkRequest(BaseModel):
    text: str
    chunk_size: int = 50


class EmbedRequest(BaseModel):
    texts: list[str]


class AddDocsRequest(BaseModel):
    ids: list[str]
    texts: list[str]
    document_id: Optional[uuid.UUID] = None


class AskRequest(BaseModel):
    query: str


class QueryRequest(BaseModel):
    query: str
    n_results: int = 3


class ScoreRequest(BaseModel):
    trace_id: str
    name: str = "user-feedback"
    value: float
    comment: Optional[str] = None


@router.post("/score")
@observe(name="RAG User Feedback")
def submit_user_score(
    request: ScoreRequest,
    current_user: User = Depends(get_current_user),
):
    """Submit user feedback/rating and link it directly to the corresponding Langfuse trace."""
    try:
        get_client().create_score(
            trace_id=request.trace_id,
            name=request.name,
            value=request.value,
            comment=request.comment,
        )
        logger.info(
            "score_submitted_successfully",
            trace_id=request.trace_id,
            value=request.value,
            organization_id=str(current_user.organization_id),
        )
        return {
            "status": "success",
            "message": "Feedback successfully recorded in Langfuse",
            "trace_id": request.trace_id,
        }
    except Exception as e:
        logger.error("score_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error during scoring: {str(e)}")


@router.post("/embed")
@observe(name="RAG Embed Texts")
def embed_texts(
    request: EmbedRequest,
    current_user: User = Depends(get_current_user),
):
    embeddings = generate_embeddings(
        request.texts, organization_id=current_user.organization_id
    )
    return {"total_embeddings": len(embeddings), "embeddings": embeddings}


@router.post("/add")
@observe(name="RAG Add Documents")
def add_to_db(
    request: AddDocsRequest,
    current_user: User = Depends(get_current_user),
):
    embeddings = generate_embeddings(
        request.texts, organization_id=current_user.organization_id
    )
    metadatas = [
        {"document_id": str(request.document_id)} if request.document_id else {}
        for _ in request.texts
    ]
    add_documents_to_db(
        organization_id=current_user.organization_id,
        ids=request.ids,
        embeddings=embeddings,
        documents=request.texts,
        metadatas=metadatas,
    )
    return {
        "status": "success",
        "message": f"Added {len(request.texts)} documents to organization collection.",
    }


@router.post("/search")
@observe(name="RAG Vector Search")
async def search_relevant_chunks(
    request: QueryRequest,
    current_user: User = Depends(get_current_user),
):
    """Search for the most relevant document chunks scoped to the current user's organization."""
    try:
        is_safe, message = GuardrailsService.validate_input_prompt(request.query)
        if not is_safe:
            logger.warning("search_query_blocked", message=message)
            raise HTTPException(status_code=400, detail=message)

        safe_query = GuardrailsService.mask_pii(request.query)

        get_client().update_current_span(
            input=safe_query,
            metadata={
                "n_results": request.n_results,
                "organization_id": str(current_user.organization_id),
            },
        )

        query_embedding = generate_embeddings(
            [safe_query], organization_id=current_user.organization_id
        )[0]
        results = search_documents(
            organization_id=current_user.organization_id,
            query_embedding=query_embedding,
            n_results=request.n_results,
        )

        output = {
            "query": safe_query,
            "results": results,
        }

        get_client().update_current_trace(output=output)
        return output

    except HTTPException:
        raise
    except Exception as e:
        logger.error("search_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error during search: {str(e)}")


@router.post("/chat")
@observe(name="RAG Chat Pipeline")
async def chat_with_documents(
    request: ChatQueryRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
):
    """Tenant-scoped RAG Chat endpoint supporting Metadata Filtering, History, Reranking, Citations, and Guardrails."""
    try:
        get_client().update_current_span(
            metadata={"organization_id": str(current_user.organization_id)}
        )
        is_safe, message = GuardrailsService.validate_input_prompt(request.query)
        if not is_safe:
            logger.warning("chat_query_blocked_by_guardrails", reason=message)
            raise HTTPException(status_code=400, detail=message)

        safe_query = GuardrailsService.mask_pii(request.query)

        logger.info(
            "rag_chat_started",
            original_query=request.query,
            safe_query=safe_query,
            filename=request.filename,
            category=request.category,
            organization_id=str(current_user.organization_id),
        )

        history_dicts = [msg.model_dump() for msg in request.history] if request.history else []

        standalone_query = rewrite_query_with_history(
            safe_query,
            history_dicts,
            organization_id=current_user.organization_id,
        )
        if standalone_query != safe_query:
            logger.info("query_rewritten", standalone_query=standalone_query)

        _ = generate_embeddings(
            [standalone_query], organization_id=current_user.organization_id
        )[0]

        # Tenant-scoped corpus for BM25 + Hybrid Retrieval
        corpus = get_all_stored_chunks(current_user.organization_id)
        if request.filename:
            corpus = [
                item for item in corpus
                if (item.get("metadata") or {}).get("filename") == request.filename
            ]
        if request.category:
            corpus = [
                item for item in corpus
                if (item.get("metadata") or {}).get("category") == request.category
            ]

        hybrid_service = HybridRetrievalService(k_rrf=60)
        hybrid_results = await hybrid_service.search(
            organization_id=current_user.organization_id,
            query=standalone_query,
            all_documents_corpus=corpus,
            top_k=request.n_results,
            filename=request.filename,
            category=request.category,
        )

        trace_id = get_client().get_current_trace_id()

        if not hybrid_results:
            logger.warning(
                "no_documents_found",
                standalone_query=standalone_query,
                organization_id=str(current_user.organization_id),
            )
            get_client().score_current_trace(
                name="no-documents-found",
                value=0.0,
                comment="System could not find any relevant chunks for this query.",
            )

            return {
                "trace_id": trace_id,
                "query": safe_query,
                "standalone_query": standalone_query,
                "answer": "No matching documents were found for the specified search criteria.",
                "sources": [],
            }

        raw_chunks = [
            {"document": doc.get("text", doc.get("document", "")), "metadata": doc.get("metadata", {})}
            for doc in hybrid_results
        ]
        logger.info("hybrid_retrieval_completed", retrieved_chunks_count=len(raw_chunks))

        reranked_chunks = rerank_documents(query=standalone_query, retrieved_chunks=raw_chunks, top_n=3)
        logger.info("reranking_completed", top_chunks_count=len(reranked_chunks))

        answer = generate_answer_with_history_and_citations(
            query=safe_query,
            retrieved_chunks=reranked_chunks,
            history=history_dicts,
            organization_id=current_user.organization_id,
        )

        logger.info("rag_chat_success")

        output = {
            "trace_id": trace_id,
            "query": safe_query,
            "standalone_query": standalone_query,
            "answer": answer,
            "sources": [
                {**item["metadata"], "content": item["document"]}
                for item in reranked_chunks
            ],
        }

        background_tasks.add_task(
            evaluate_rag_trace_background,
            trace_id=trace_id,
            query=safe_query,
            retrieved_chunks=reranked_chunks,
            answer=answer,
        )

        return output

    except HTTPException:
        raise
    except genai.errors.APIError as e:
        logger.error("rag_llm_provider_failed", error=str(e), exc_info=True)
        status_code = e.code if 400 <= e.code < 600 else 502
        raise HTTPException(
            status_code=status_code,
            detail=f"LLM provider request failed: {e.message or str(e)}",
        )
    except Exception as e:
        logger.error("rag_chat_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error in RAG chat processing: {str(e)}")


@router.post("/chat/stream")
@observe(name="RAG Chat Stream Pipeline")
async def chat_stream_documents(
    request: ChatQueryRequest,
    current_user: User = Depends(get_current_user),
):
    """Tenant-scoped RAG Chat Streaming endpoint using async streaming via llm_service."""
    try:
        get_client().update_current_span(
            metadata={"organization_id": str(current_user.organization_id)}
        )
        is_safe, message = GuardrailsService.validate_input_prompt(request.query)
        if not is_safe:
            logger.warning("stream_query_blocked_by_guardrails", reason=message)
            raise HTTPException(status_code=400, detail=message)

        safe_query = GuardrailsService.mask_pii(request.query)
        history_dicts = [msg.model_dump() for msg in request.history] if request.history else []
        standalone_query = rewrite_query_with_history(
            safe_query,
            history_dicts,
            organization_id=current_user.organization_id,
        )

        corpus = get_all_stored_chunks(current_user.organization_id)
        if request.filename:
            corpus = [
                item for item in corpus
                if (item.get("metadata") or {}).get("filename") == request.filename
            ]
        if request.category:
            corpus = [
                item for item in corpus
                if (item.get("metadata") or {}).get("category") == request.category
            ]

        hybrid_service = HybridRetrievalService(k_rrf=60)
        hybrid_results = await hybrid_service.search(
            organization_id=current_user.organization_id,
            query=standalone_query,
            all_documents_corpus=corpus,
            top_k=request.n_results,
            filename=request.filename,
            category=request.category,
        )

        if not hybrid_results:
            async def empty_generator():
                yield "No matching documents were found for the specified search criteria."
            return StreamingResponse(empty_generator(), media_type="text/plain")

        raw_chunks = [
            {"document": doc.get("text", doc.get("document", "")), "metadata": doc.get("metadata", {})}
            for doc in hybrid_results
        ]
        reranked_chunks = rerank_documents(query=standalone_query, retrieved_chunks=raw_chunks, top_n=3)

        return StreamingResponse(
            stream_answer_with_history_and_citations(
                query=safe_query,
                retrieved_chunks=reranked_chunks,
                history=history_dicts,
                organization_id=current_user.organization_id,
            ),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache"},
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("rag_chat_stream_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error in RAG streaming chat: {str(e)}")