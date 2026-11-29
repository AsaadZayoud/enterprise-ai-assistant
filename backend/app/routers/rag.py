# backend/app/routers/rag.py

from typing import Any, Dict, List, Optional
from backend.app.services.guardrails_service import GuardrailsService
from backend.app.services.hybrid_retrieval import HybridRetrievalService
from fastapi import APIRouter, HTTPException, BackgroundTasks
from backend.app.services.eval_service import evaluate_rag_trace_background
from pydantic import BaseModel
from backend.app.core.logging import get_logger
from backend.app.services.embedding_service import generate_embeddings
from backend.app.services.reranker_service import rerank_documents
from backend.app.services.vector_db import add_documents_to_db, search_documents
from backend.app.services.llm_service import generate_answer_with_history_and_citations, get_llm_client, rewrite_query_with_history, stream_answer_with_history_and_citations
from backend.app.services.vector_db import collection, search_documents
from google import genai
from google.genai import types
from langfuse import get_client, observe
from fastapi.responses import StreamingResponse


router = APIRouter(prefix="/rag", tags=["RAG & Search"])
logger = get_logger(__name__)

class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5

class SearchResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]

def get_all_stored_chunks() -> List[Dict[str, Any]]:
    try:
        data = collection.get(include=["documents", "metadatas"])
        ids = data.get("ids", [])
        documents = data.get("documents", [])
        metadatas = data.get("metadatas", [])

        corpus = []
        for i in range(len(ids)):
            corpus.load if hasattr(corpus, 'load') else None # Safe guard
            corpus.append({
                "id": ids[i],
                "text": documents[i],
                "metadata": metadatas[i] if metadatas and i < len(metadatas) else {}
            })
        return corpus
    except Exception as e:    
        logger.error("failed_to_retrieve_chunks", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error retrieving stored chunks: {str(e)}")




class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str

class ChatQueryRequest(BaseModel):
    query: str
    history: Optional[List[Message]] = []
    filename: Optional[str] = None  # Filter by specific file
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

class AskRequest(BaseModel):
    query: str

class QueryRequest(BaseModel):
    query: str
    n_results: int = 3


class ScoreRequest(BaseModel):
    trace_id: str
    name: str = "user-feedback"  # Metric name in Langfuse (e.g., 'user-feedback', 'thumbs-rating')
    value: float                # Score value: 1.0 (positive/thumbs-up), -1.0 (negative/thumbs-down), or scale 1-5
    comment: Optional[str] = None # Optional user comment or reasoning


@router.post("/score")
@observe(name="RAG User Feedback")
def submit_user_score(request: ScoreRequest):
    """
    Submit user feedback/rating and link it directly to the corresponding Langfuse trace.
    """
    try:
        get_client().create_score(
            trace_id=request.trace_id,
            name=request.name,
            value=request.value,
            comment=request.comment
        )
        logger.info("score_submitted_successfully", trace_id=request.trace_id, value=request.value)
        return {
            "status": "success",
            "message": "Feedback successfully recorded in Langfuse",
            "trace_id": request.trace_id
        }
    except Exception as e:
        logger.error("score_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error during scoring: {str(e)}")

@router.post("/embed")
@observe(name="RAG Embed Texts")
def embed_texts(request: EmbedRequest):
    embeddings = generate_embeddings(request.texts)
    return {"total_embeddings": len(embeddings), "embeddings": embeddings}

@router.post("/add")
@observe(name="RAG Add Documents")
def add_to_db(request: AddDocsRequest):
    embeddings = generate_embeddings(request.texts)
    add_documents_to_db(request.ids, embeddings, request.texts)
    return {"status": "success", "message": f"Added {len(request.texts)} documents to database."}

@router.post("/search")
@observe(name="RAG Vector Search")
async def search_relevant_chunks(request: QueryRequest):
    """
    Search for the most relevant document chunks based on user query.
    """
    try:
        is_safe, message = GuardrailsService.validate_input_prompt(request.query)
        if not is_safe:
            logger.warning("search_query_blocked", message=message)
            raise HTTPException(status_code=400, detail=message)

        safe_query = GuardrailsService.mask_pii(request.query)

        get_client().update_current_trace(
            input=safe_query,
            tags=["rag", "search"],
            metadata={"n_results": request.n_results}
        )
        
        # 1. Generate embedding for the user query
        query_embedding = generate_embeddings([safe_query])[0]
        
        # 2. Search the vector database for similar chunks
        results = search_documents(query_embedding=query_embedding, n_results=request.n_results)
        
        output = {
            "query": safe_query,
            "results": results
        }
        
        get_client().update_current_trace(output=output)
        return output
        
    except Exception as e:
        logger.error("search_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error during search: {str(e)}")
    
@router.post("/chat")
@observe(name="RAG Chat Pipeline")
async def chat_with_documents(request: ChatQueryRequest,
                              background_tasks: BackgroundTasks
                              ):
    """
    RAG Chat endpoint supporting Metadata Filtering, History, Reranking, Citations, and Security Guardrails.
    """
    try:
        # 1. Input Validation (Guardrails)
        is_safe, message = GuardrailsService.validate_input_prompt(request.query)
        if not is_safe:
            logger.warning("chat_query_blocked_by_guardrails", reason=message)
            raise HTTPException(status_code=400, detail=message)

        # 2. PII Sanitization
        safe_query = GuardrailsService.mask_pii(request.query)

        logger.info("rag_chat_started", original_query=request.query, safe_query=safe_query, filename=request.filename, category=request.category)

        history_dicts = [msg.model_dump() for msg in request.history] if request.history else []

        # 3. Query Rewriting
        standalone_query = rewrite_query_with_history(safe_query, history_dicts)
        if standalone_query != safe_query:
            logger.info("query_rewritten", standalone_query=standalone_query)

        # 4. Embedding Generation
        query_embedding = generate_embeddings([standalone_query])[0]

        # 5. Build Metadata Filter
        where_filter = {}
        if request.filename:
            where_filter["filename"] = request.filename
        if request.category:
            where_filter["category"] = request.category

        if len(where_filter) > 1:
            where_filter = {"$and": [{k: v} for k, v in where_filter.items()]}
        elif not where_filter:
            where_filter = None

        # 6. Hybrid Retrieval (Vector + BM25 Keyword Search via RRF)
        corpus = get_all_stored_chunks() # Fetches stored chunks for BM25
        
        hybrid_service = HybridRetrievalService(k_rrf=60)
        hybrid_results = await hybrid_service.search(
            query=standalone_query,
            all_documents_corpus=corpus,
            top_k=request.n_results
        )

        trace_id = get_client().get_current_trace_id()

        if not hybrid_results:
            logger.warning("no_documents_found",standalone_query=standalone_query)
        
            get_client().score_current_trace(
                name="no-documents-found",
                value=0.0,
                comment="System could not find any relevant chunks for this query."
            )

            return {
                "trace_id": trace_id,
                "query": safe_query,
                "standalone_query": standalone_query,
                "answer": "No matching documents were found for the specified search criteria.",
                "sources": [],
            }

        # Convert results to the format expected by rerank_documents
        raw_chunks = [
            {"document": doc.get("text", doc.get("document", "")), "metadata": doc.get("metadata", {})}
            for doc in hybrid_results
        ]
        logger.info("hybrid_retrieval_completed", retrieved_chunks_count=len(raw_chunks))

        # 7. Reranking
        reranked_chunks = rerank_documents(query=standalone_query, retrieved_chunks=raw_chunks, top_n=3)
        logger.info("reranking_completed", top_chunks_count=len(reranked_chunks))

        # 8. LLM Generation
        answer = generate_answer_with_history_and_citations(
            query=safe_query,
            retrieved_chunks=reranked_chunks,
            history=history_dicts,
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
async def chat_stream_documents(request: ChatQueryRequest):
    """
    RAG Chat Streaming endpoint using async streaming via llm_service.
    """
    try:
        # 1. Input Validation (Guardrails)
        is_safe, message = GuardrailsService.validate_input_prompt(request.query)
        if not is_safe:
            logger.warning("stream_query_blocked_by_guardrails", reason=message)
            raise HTTPException(status_code=400, detail=message)

        # 2. PII Sanitization & Query Rewriting
        safe_query = GuardrailsService.mask_pii(request.query)
        history_dicts = [msg.model_dump() for msg in request.history] if request.history else []
        standalone_query = rewrite_query_with_history(safe_query, history_dicts)

        # 3. Hybrid Retrieval
        corpus = get_all_stored_chunks()
        hybrid_service = HybridRetrievalService(k_rrf=60)
        hybrid_results = await hybrid_service.search(
            query=standalone_query,
            all_documents_corpus=corpus,
            top_k=request.n_results
        )

        if not hybrid_results:
            async def empty_generator():
                yield "No matching documents were found for the specified search criteria."
            return StreamingResponse(empty_generator(), media_type="text/plain")

        # 4. Reranking
        raw_chunks = [
            {"document": doc.get("text", doc.get("document", "")), "metadata": doc.get("metadata", {})}
            for doc in hybrid_results
        ]
        reranked_chunks = rerank_documents(query=standalone_query, retrieved_chunks=raw_chunks, top_n=3)

        # 5. Delegate async streaming directly to llm_service
        return StreamingResponse(
            stream_answer_with_history_and_citations(
                query=safe_query,
                retrieved_chunks=reranked_chunks,
                history=history_dicts,
            ),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache"}
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("rag_chat_stream_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error in RAG streaming chat: {str(e)}")