# backend/app/routers/documents.py


import uuid
from typing import Dict, Any
from fastapi import APIRouter, UploadFile, File, HTTPException , BackgroundTasks , status
from backend.app.services.document_service import delete_document_service, extract_text_from_file
from backend.app.services.text_processor import chunk_text_with_metadata
from backend.app.services.embedding_service import generate_embeddings
from backend.app.services.vector_db import add_documents_to_db

router = APIRouter(prefix="/documents", tags=["Documents"])


document_status_store: Dict[str, Dict[str, Any]] = {}  # In-memory store for document processing status

def process_document_background(document_id:str, content: bytes, filename: str):
    """
    Background task to process the uploaded document: extract text, chunk, embed, and store in DB.
    """

    try:
        document_status_store[document_id] = {"status": "Processing", "filename": filename}

        # 1. Extract the full text
        text = extract_text_from_file(content, filename)

        # 2. Chunk the text and add metadata
        chunks_data = chunk_text_with_metadata(text=text, filename=filename, chunk_size=500 , overlap=50)

        if not chunks_data:
            document_status_store[document_id] = {"status": "Failed", "error": "No text chunks generated."}
            return
        
        # Extract only the text strings from the chunks to send to the embedding model
        texts_to_embed = [chunk["text"] for chunk in chunks_data]

        # 3. Generate embeddings using BGE-M3
        embeddings = generate_embeddings(texts_to_embed)

        # 4. Store in ChromaDB
        chunk_ids = [chunk["chunk_id"] for chunk in chunks_data]
        metadatas = [chunk["metadata"] for chunk in chunks_data]

        add_documents_to_db(ids=chunk_ids, embeddings=embeddings, documents=texts_to_embed, metadatas=metadatas)

        document_status_store[document_id] = {"status": "Completed", "filename": filename,"chunks_count": len(chunks_data)}
    except Exception as e:
        document_status_store[document_id] = {"status": "Failed", "filename": filename}
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@router.post("/upload")
async def upload_document(
    backgroundTasks : BackgroundTasks,
    file: UploadFile = File(...)):
    """
    Upload a document, extract text, chunk it, generate embeddings, and store in Vector DB.
    """
    if not file.filename.lower().endswith((".pdf", ".txt")):
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported.")

    document_id = str(uuid.uuid4())  # Generate a unique ID for the document
    content = await file.read()

    document_status_store[document_id] = {"status": "pending", "filename": file.filename}
    
    backgroundTasks.add_task(
        process_document_background,
        document_id=document_id,
        content=content,
        filename=file.filename
    )

    return {"document_id": document_id, "status": "pending", "filename": file.filename,
           "message": "Document upload accepted. Processing started in the background."
            }


@router.get("/{document_id}/status")
async def get_document_status(document_id: str):
    """
    Check the processing status of an uploaded document (Polling endpoint).
    """
    if document_id not in document_status_store:
        raise HTTPException(status_code=404, detail="Document ID not found.")

    return document_status_store[document_id]

@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
async def delete_document(document_id: str):
    """
    Delete a document and its associated chunks from ChromaDB.
    """
    if document_id not in document_status_store:
        raise HTTPException(status_code=404, detail="Document ID not found.")

    # Here you can add logic to determine the file path if needed
    # For example, if you store the file path in the status store, you can retrieve it
    file_path = None  # Replace with actual logic to get the file path if applicable

    result = await delete_document_service(document_id=document_id, file_path=file_path)

    # Remove the document from the status store after deletion
    del document_status_store[document_id]

    return result