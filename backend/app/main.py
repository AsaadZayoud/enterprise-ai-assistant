from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langfuse import get_client

from backend.app.core.config import settings
from backend.app.core.database import Base, engine
from backend.app.core.logging import get_logger, setup_logging
from backend.app.middleware.logging_middleware import structlog_middleware
from backend.app.models import db_models  # noqa: F401 - Register ORM models with Base.metadata
from backend.app.routers import auth, documents, rag

# 1. Initialize structured logging configuration
setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 🟢 Startup
    logger.info(
        "application_startup",
        project_name=settings.PROJECT_NAME,
        debug=settings.DEBUG,
    )
    langfuse_client = get_client()

    # Initialize PostgreSQL tables (use Alembic migrations for production schema changes)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("database_tables_initialized")
    except Exception as e:
        logger.error("database_initialization_failed", error=str(e), exc_info=True)
        raise

    yield

    # 🔴 Shutdown
    try:
        langfuse_client.flush()
        logger.info("langfuse_traces_flushed_successfully")
    except Exception as e:
        logger.error("langfuse_flush_failed", error=str(e))

    try:
        await engine.dispose()
        logger.info("database_engine_disposed")
    except Exception as e:
        logger.error("database_dispose_failed", error=str(e))

    logger.info("application_shutdown")


# 2. Initialize FastAPI App with Lifespan
app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    debug=settings.DEBUG,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Register Middleware
app.middleware("http")(structlog_middleware)

# 4. Include API Routers
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(rag.router)


@app.get("/")
async def root():
    logger.info("root_endpoint_accessed")
    return {"message": f"Welcome to {settings.PROJECT_NAME} API"}


@app.get("/health")
def health_check():
    return {"status": "ok", "message": "API is running successfully!"}