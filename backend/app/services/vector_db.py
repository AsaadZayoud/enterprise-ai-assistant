import os
import uuid
from typing import Any, Optional
import chromadb
from backend.app.core.config import settings

DB_PATH = os.path.abspath(settings.CHROMA_DB_PATH)
os.makedirs(DB_PATH, exist_ok=True)

# Initialize ChromaDB client (local persistent storage)
chroma_client = chromadb.PersistentClient(path=DB_PATH)


def get_org_collection(organization_id: uuid.UUID):
    """Return an isolated ChromaDB collection scoped to a single organization."""
    collection_name = f"org_{str(organization_id).replace('-', '_')}_documents"
    return chroma_client.get_or_create_collection(name=collection_name)


def add_documents_to_db(
    organization_id: uuid.UUID,
    ids: list[str],
    embeddings: list[list[float]],
    documents: list[str],
    metadatas: Optional[list[dict[str, Any]]] = None,
) -> None:
    """Add documents, their embeddings, and tenant metadata to the organization's collection."""
    if not ids:
        return

    collection = get_org_collection(organization_id)
    org_str = str(organization_id)

    scoped_metadatas: list[dict[str, Any]] = []
    for i in range(len(ids)):
        base_meta: dict[str, Any] = (
            dict(metadatas[i]) if metadatas and i < len(metadatas) else {}
        )
        base_meta["organization_id"] = org_str
        scoped_metadatas.append(base_meta)

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=scoped_metadatas,
    )


def search_documents(
    organization_id: uuid.UUID,
    query_embedding: list[float],
    n_results: int = 10,
    where_filter: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Search only within the given organization's ChromaDB collection."""
    collection = get_org_collection(organization_id)

    org_condition: dict[str, Any] = {"organization_id": str(organization_id)}
    if where_filter:
        final_where: dict[str, Any] = {"$and": [org_condition, where_filter]}
    else:
        final_where = org_condition

    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
        "where": final_where,
    }

    results = collection.query(**query_kwargs)
    return results


def delete_document_from_db(organization_id: uuid.UUID, document_id: uuid.UUID) -> None:
    """Delete all vector chunks belonging to a specific document inside an organization."""
    collection = get_org_collection(organization_id)
    collection.delete(
        where={
            "$and": [
                {"organization_id": str(organization_id)},
                {"document_id": str(document_id)},
            ]
        }
    )