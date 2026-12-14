from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.database import get_db
from backend.app.core.logging import get_logger
from backend.app.core.security import get_current_user
from backend.app.models.auth_schemas import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserProfileResponse,
)
from backend.app.models.db_models import Organization, User
from backend.app.services.auth_service import (
    create_access_token,
    hash_password,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])
logger = get_logger(__name__)


async def _authenticate_user(
    email: str,
    password: str,
    db: AsyncSession,
) -> User:
    result = await db.execute(select(User).where(User.email == email))
    user = result.scalar_one_or_none()

    if not user or not verify_password(password, user.hashed_password):
        logger.warning("login_failed", email=email)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        )

    return user


def _create_token_response(user: User) -> TokenResponse:
    access_token = create_access_token(
        user_id=user.id,
        organization_id=user.organization_id,
        role=user.role,
    )
    return TokenResponse(
        access_token=access_token,
        user_id=user.id,
        organization_id=user.organization_id,
        role=user.role,
    )


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register_organization_and_admin(
    request: RegisterRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Create a new organization (tenant) and its initial admin user, returning a JWT token.
    """
    # 1. Check if email is already registered
    existing_user_result = await db.execute(select(User).where(User.email == request.email))
    if existing_user_result.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email is already registered.",
        )

    # 2. Check if organization name already exists
    existing_org_result = await db.execute(
        select(Organization).where(Organization.name == request.organization_name)
    )
    if existing_org_result.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Organization name is already taken.",
        )

    # 3. Create organization and admin user atomically
    new_org = Organization(name=request.organization_name, plan="free")
    db.add(new_org)
    await db.flush()  # Populate new_org.id before creating the user

    new_user = User(
        email=request.email,
        hashed_password=hash_password(request.password),
        role="admin",
        organization_id=new_org.id,
    )
    db.add(new_user)
    await db.commit()
    await db.refresh(new_user)

    logger.info(
        "organization_registered",
        organization_id=str(new_org.id),
        user_id=str(new_user.id),
    )

    access_token = create_access_token(
        user_id=new_user.id,
        organization_id=new_org.id,
        role=new_user.role,
    )

    return TokenResponse(
        access_token=access_token,
        user_id=new_user.id,
        organization_id=new_org.id,
        role=new_user.role,
    )


@router.post("/login", response_model=TokenResponse)
async def login_user(
    request: LoginRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Authenticate an existing user with email and password and return a JWT token.
    """
    user = await _authenticate_user(request.email, request.password, db)

    logger.info("user_logged_in", user_id=str(user.id), organization_id=str(user.organization_id))
    return _create_token_response(user)


@router.post("/token", response_model=TokenResponse)
async def login_for_oauth2(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: AsyncSession = Depends(get_db),
):
    """Authenticate Swagger's OAuth2 password flow and return a bearer token."""
    user = await _authenticate_user(form_data.username, form_data.password, db)

    logger.info(
        "user_logged_in",
        user_id=str(user.id),
        organization_id=str(user.organization_id),
    )
    return _create_token_response(user)


@router.get("/me", response_model=UserProfileResponse)
async def get_my_profile(current_user: User = Depends(get_current_user)):
    """
    Return the currently authenticated user's profile.
    """
    return UserProfileResponse(
        id=current_user.id,
        email=current_user.email,
        role=current_user.role,
        organization_id=current_user.organization_id,
        is_active=current_user.is_active,
    )