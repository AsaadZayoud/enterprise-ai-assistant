import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from backend.app.core.security import get_current_user
from backend.app.services.auth_service import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from backend.app.services.text_processor import chunk_text_with_metadata
from backend.app.services.vector_db import (
    add_documents_to_db,
    delete_document_from_db,
    get_org_collection,
    search_documents,
)


def test_chunk_text_with_metadata_creates_overlapping_chunks():
    result = chunk_text_with_metadata(
        "one two three four five",
        "report.pdf",
        chunk_size=3,
        overlap=1,
    )

    assert [item["text"] for item in result] == [
        "one two three",
        "three four five",
        "five",
    ]
    assert result[0]["metadata"] == {"filename": "report.pdf", "chunk_index": 0}
    assert result[1]["chunk_id"] == "report.pdf_chunk_1"


def test_password_hash_and_jwt_round_trip():
    password = "test-password"
    hashed = hash_password(password)
    user_id = uuid.uuid4()
    organization_id = uuid.uuid4()

    assert verify_password(password, hashed)
    assert not verify_password("wrong-password", hashed)

    token = create_access_token(user_id, organization_id, "admin")
    payload = decode_access_token(token)

    assert payload["sub"] == str(user_id)
    assert payload["org_id"] == str(organization_id)
    assert payload["role"] == "admin"


@patch("backend.app.services.vector_db.chroma_client")
def test_vector_collections_are_isolated_by_organization(mock_client):
    organization_a = uuid.uuid4()
    organization_b = uuid.uuid4()

    get_org_collection(organization_a)
    get_org_collection(organization_b)

    names = [call.kwargs["name"] for call in mock_client.get_or_create_collection.call_args_list]
    assert len(set(names)) == 2
    assert str(organization_a).replace("-", "_") in names[0]
    assert str(organization_b).replace("-", "_") in names[1]


@patch("backend.app.services.vector_db.get_org_collection")
def test_vector_add_and_search_apply_org_metadata(mock_get_collection):
    collection = MagicMock()
    mock_get_collection.return_value = collection
    organization_id = uuid.uuid4()

    add_documents_to_db(
        organization_id,
        ["chunk-1"],
        [[0.1, 0.2]],
        ["document text"],
        [{"filename": "report.pdf"}],
    )

    metadata = collection.add.call_args.kwargs["metadatas"][0]
    assert metadata["organization_id"] == str(organization_id)

    search_documents(organization_id, [0.1, 0.2], n_results=3)
    where = collection.query.call_args.kwargs["where"]
    assert where["organization_id"] == str(organization_id)


@patch("backend.app.services.vector_db.get_org_collection")
def test_vector_delete_is_scoped_to_document(mock_get_collection):
    collection = MagicMock()
    mock_get_collection.return_value = collection
    organization_id = uuid.uuid4()
    document_id = uuid.uuid4()

    delete_document_from_db(organization_id, document_id)

    where = collection.delete.call_args.kwargs["where"]
    assert where["$and"][0]["organization_id"] == str(organization_id)
    assert where["$and"][1]["document_id"] == str(document_id)


@pytest.mark.asyncio
@patch("backend.app.core.security.decode_access_token")
async def test_get_current_user_rejects_unknown_user(mock_decode):
    mock_decode.return_value = {"sub": str(uuid.uuid4())}
    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(scalar_one_or_none=lambda: None)
        )
    )

    with pytest.raises(HTTPException) as exc:
        await get_current_user(token="invalid", db=db)

    assert exc.value.status_code == 401
