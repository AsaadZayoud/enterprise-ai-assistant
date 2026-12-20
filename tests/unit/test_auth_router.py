import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.core.database import get_db
from backend.app.routers import auth


def test_oauth2_token_endpoint_accepts_form_credentials(monkeypatch):
    user = SimpleNamespace(
        id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        email="admin@example.com",
        hashed_password="hashed-password",
        role="admin",
        is_active=True,
    )
    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(
                scalar_one_or_none=lambda: user,
            )
        )
    )
    mock_verify_password = Mock(return_value=True)
    monkeypatch.setattr(auth, "verify_password", mock_verify_password)
    monkeypatch.setattr(
        auth, "create_access_token", Mock(return_value="test-token")
    )

    app = FastAPI()
    app.include_router(auth.router)
    app.dependency_overrides[get_db] = lambda: db

    with TestClient(app) as client:
        response = client.post(
            "/auth/token",
            data={"username": user.email, "password": "valid-password"},
        )
        token_url = app.openapi()["components"]["securitySchemes"][
            "OAuth2PasswordBearer"
        ]["flows"]["password"]["tokenUrl"]

    assert response.status_code == 200
    assert response.json() == {
        "access_token": "test-token",
        "token_type": "bearer",
        "user_id": str(user.id),
        "organization_id": str(user.organization_id),
        "role": "admin",
    }
    assert token_url == "/auth/token"
    db.execute.assert_awaited_once()
    mock_verify_password.assert_called_once_with(
        "valid-password", user.hashed_password
    )


def test_login_returns_tenant_token(monkeypatch):
    user = SimpleNamespace(
        id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        hashed_password="hashed",
        is_active=True,
        role="admin",
    )
    db = SimpleNamespace(
        execute=AsyncMock(
            return_value=SimpleNamespace(scalar_one_or_none=lambda: user)
        )
    )
    monkeypatch.setattr(auth, "verify_password", lambda *_: True)
    monkeypatch.setattr(auth, "create_access_token", lambda **_: "login-token")

    app = FastAPI()
    app.include_router(auth.router)
    app.dependency_overrides[get_db] = lambda: db

    with TestClient(app) as client:
        response = client.post(
            "/auth/login",
            json={"email": "admin@example.com", "password": "valid-password"},
        )

    assert response.status_code == 200
    assert response.json()["access_token"] == "login-token"
