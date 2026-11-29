# backend/app/services/document_service.py

import io
import os
from pypdf import PdfReader
from backend.app.services.vector_db import collection


def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """
    Extract text from uploaded file bytes based on the file extension.
    Currently supports .txt and .pdf files.
    """
    # Convert filename to lowercase for safer comparison
    filename = filename.lower()

    if filename.endswith(".txt"):
        # Decode plain text files
        return file_bytes.decode("utf-8")

    elif filename.endswith(".pdf"):
        # Read PDF files directly from memory using io.BytesIO
        reader = PdfReader(io.BytesIO(file_bytes))
        extracted_text = ""

        # Loop through all pages and extract text
        for page in reader.pages:
            text = page.extract_text()
            if text:
                extracted_text += text + "\n"

        return extracted_text

    else:
        # If the file format is not supported, raise an error
        raise ValueError(f"Unsupported file format for: {filename}")


async def delete_document_service(document_id: str, file_path: str = None):
    """
    Safely deletes a document and all its associated chunks from ChromaDB
    and removes the physical file from disk if it exists.
    """
    try:
        # 1. Clean up associated chunks from ChromaDB using metadata filtering
        # ChromaDB allows filtering deletions by metadata
        collection.delete(where={"document_id": document_id})
    except Exception as e:
        print(
            f"⚠️ Warning: Failed to delete chunks from ChromaDB for "
            f"document {document_id}: {e}"
        )

    # 2. Remove the physical file from disk if a valid file path is provided
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
            print(f"✅ Successfully deleted file: {file_path}")
        except Exception as e:
            print(f"⚠️ Warning: Failed to delete file {file_path}: {e}")

    return {
        "status": "success",
        "message": (
            f"Document {document_id} and its vector chunks were "
            "deleted successfully."
        ),
    }
