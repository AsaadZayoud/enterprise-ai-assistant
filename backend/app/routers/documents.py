import uuid
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.database import AsyncSessionLocal, get_db
from backend.app.core.security import get_current_user
from backend.app.models.db_models import Document, User
from backend.app.services.document_service import delete_document_service, extract_text_from_file
from backend.app.services.embedding_service import generate_embeddings
from backend.app.services.text_processor import chunk_text_with_metadata
from backend.app.services.vector_db import add_documents_to_db, delete_document_from_db

router = APIRouter(prefix="/documents", tags=["Documents"])


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    content_type: Optional[str]
    file_size: Optional[int]
    chunk_count: int
    status: str
    organization_id: uuid.UUID
    uploaded_by: Optional[uuid.UUID]
    created_at: datetime


class DocumentUploadAcceptedResponse(BaseModel):
    document_id: uuid.UUID
    status: str
    filename: str
    message: str


async def process_document_background(
    document_id: uuid.UUID,
    organization_id: uuid.UUID,
    content: bytes,
    filename: str,
) -> None:
    """Extract text, chunk, embed, and index document chunks in the tenant's ChromaDB collection."""
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Document).where(
                Document.id == document_id,
                Document.organization_id == organization_id,
            )
        )
        doc = result.scalar_one_or_none()
        if not doc:
            return

        doc.status = "processing"
        await db.commit()

        try:
            text = extract_text_from_file(content, filename)
            chunks_data = chunk_text_with_metadata(
                text=text,
                filename=filename,
                chunk_size=500,
                overlap=50,
            )

            if not chunks_data:
                doc.status = "failed"
                await db.commit()
                return

            texts_to_embed = [chunk["text"] for chunk in chunks_data]
            embeddings = generate_embeddings(
                texts_to_embed, organization_id=organization_id
            )

            chunk_ids = [chunk["chunk_id"] for chunk in chunks_data]
            metadatas: list[dict[str, Any]] = []
            for chunk in chunks_data:
                meta = dict(chunk.get("metadata") or {})
                meta["document_id"] = str(document_id)
                meta["organization_id"] = str(organization_id)
                metadatas.append(meta)

            add_documents_to_db(
                organization_id=organization_id,
                ids=chunk_ids,
                embeddings=embeddings,
                documents=texts_to_embed,
                metadatas=metadatas,
            )

            doc.chunk_count = len(chunks_data)
            doc.status = "ready"
            await db.commit()

        except Exception:
            doc.status = "failed"
            await db.commit()


@router.post(
    "/upload",
    response_model=DocumentUploadAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentUploadAcceptedResponse:
    """Upload a document for the current user's organization and index in background."""
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Filename is required.")

    if not file.filename.lower().endswith((".pdf", ".txt")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF and TXT files are supported.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    new_doc = Document(
        filename=file.filename,
        content_type=file.content_type,
        file_size=len(content),
        chunk_count=0,
        status="pending",
        organization_id=current_user.organization_id,
        uploaded_by=current_user.id,
    )
    db.add(new_doc)
    await db.commit()
    await db.refresh(new_doc)

    background_tasks.add_task(
        process_document_background,
        document_id=new_doc.id,
        organization_id=current_user.organization_id,
        content=content,
        filename=file.filename,
    )

    return DocumentUploadAcceptedResponse(
        document_id=new_doc.id,
        status=new_doc.status,
        filename=new_doc.filename,
        message="Document upload accepted. Processing started in the background.",
    )



@router.get("/", response_model=list[DocumentResponse])
async def list_documents(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[DocumentResponse]:
    """List all documents belonging to the current user's organization."""
    result = await db.execute(
        select(Document)
        .where(Document.organization_id == current_user.organization_id)
        .order_by(Document.created_at.desc())
    )
    docs = result.scalars().all()
    return [DocumentResponse.model_validate(doc) for doc in docs]


@router.get("/{document_id}/status", response_model=DocumentResponse)
async def get_document_status(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentResponse:
    """Get processing status and metadata for a document in the current user's organization."""
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.organization_id == current_user.organization_id,
        )
    )
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    return DocumentResponse.model_validate(doc)


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
async def delete_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Delete a document from ChromaDB, disk (if present), and PostgreSQL within the user's organization."""
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.organization_id == current_user.organization_id,
        )
    )
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    await delete_document_service(
        document_id=str(doc.id),
        organization_id=current_user.organization_id,
        file_path=None,
    )

    await db.delete(doc)
    await db.commit()

    return {"detail": "Document deleted successfully.", "document_id": str(document_id)}