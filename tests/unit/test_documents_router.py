import io
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.core.database import get_db
from backend.app.core.security import get_current_user
from backend.app.routers import documents


organization_id = uuid.uuid4()
user = SimpleNamespace(
    id=uuid.uuid4(),
    organization_id=organization_id,
)

app = FastAPI()
app.include_router(documents.router)
app.dependency_overrides[get_current_user] = lambda: user


@patch("backend.app.routers.documents.process_document_background")
def test_upload_document(mock_process):
    async def refresh_document(document):
        document.id = uuid.uuid4()

    db = SimpleNamespace(
        add=MagicMock(),
        commit=AsyncMock(),
        refresh=AsyncMock(side_effect=refresh_document),
    )
    app.dependency_overrides[get_db] = lambda: db

    with TestClient(app) as client:
        response = client.post(
            "/documents/upload",
            files={"file": ("report.txt", io.BytesIO(b"hello"), "text/plain")},
        )

    assert response.status_code == 202
    assert response.json()["status"] == "pending"
    db.add.assert_called_once()


def test_list_documents():
    document_id = uuid.uuid4()
    document = SimpleNamespace(
        id=document_id,
        filename="report.txt",
        content_type="text/plain",
        file_size=5,
        chunk_count=1,
        status="ready",
        organization_id=organization_id,
        uploaded_by=user.id,
        created_at=__import__("datetime").datetime.now(),
    )
    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(
                scalars=lambda: SimpleNamespace(all=lambda: [document])
            )
        )
    )
    app.dependency_overrides[get_db] = lambda: db

    with TestClient(app) as client:
        response = client.get("/documents/")

    assert response.status_code == 200
    assert response.json()[0]["id"] == str(document_id)


def test_get_document_status():
    document_id = uuid.uuid4()
    document = SimpleNamespace(
        id=document_id,
        filename="report.txt",
        content_type="text/plain",
        file_size=5,
        chunk_count=1,
        status="ready",
        organization_id=organization_id,
        uploaded_by=user.id,
        created_at=__import__("datetime").datetime.now(),
    )
    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(scalar_one_or_none=lambda: document)
        )
    )
    app.dependency_overrides[get_db] = lambda: db

    with TestClient(app) as client:
        response = client.get(f"/documents/{document_id}/status")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


@patch("backend.app.routers.documents.delete_document_service", new_callable=AsyncMock)
def test_delete_document(mock_delete):
    document_id = uuid.uuid4()
    document = SimpleNamespace(id=document_id)
    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(scalar_one_or_none=lambda: document)
        ),
        delete=AsyncMock(),
        commit=AsyncMock(),
    )
    app.dependency_overrides[get_db] = lambda: db

    with TestClient(app) as client:
        response = client.delete(f"/documents/{document_id}")

    assert response.status_code == 200
    assert response.json()["document_id"] == str(document_id)
    mock_delete.assert_awaited_once()


@patch("backend.app.routers.documents.add_documents_to_db")
@patch("backend.app.routers.documents.generate_embeddings")
@patch("backend.app.routers.documents.chunk_text_with_metadata")
@patch("backend.app.routers.documents.extract_text_from_file")
async def test_process_document_background(
    mock_extract,
    mock_chunk,
    mock_embeddings,
    mock_add,
):
    document = SimpleNamespace(id=uuid.uuid4(), status="pending", chunk_count=0)
    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(scalar_one_or_none=lambda: document)
        ),
        commit=AsyncMock(),
    )
    session_context = MagicMock()
    session_context.__aenter__ = AsyncMock(return_value=db)
    session_context.__aexit__ = AsyncMock(return_value=False)

    mock_extract.return_value = "document text"
    mock_chunk.return_value = [
        {
            "chunk_id": "chunk-1",
            "text": "document text",
            "metadata": {"filename": "report.txt"},
        }
    ]
    mock_embeddings.return_value = [[0.1, 0.2]]

    with patch(
        "backend.app.routers.documents.AsyncSessionLocal",
        return_value=session_context,
    ):
        await documents.process_document_background(
            document_id=document.id,
            organization_id=organization_id,
            content=b"document text",
            filename="report.txt",
        )

    assert document.status == "ready"
    assert document.chunk_count == 1
    mock_add.assert_called_once()
