from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """
    Centralized Application Configuration.
    Validates enviromment variables as startup
    """

    # Enviroment & Server
    PROJECT_NAME: str = "Enterprise AI Assistent"
    DEBUG: bool = True

    # LLM & API Keys
    GEMINI_API_KEY: str

    # Vector DB
    CHROMA_DB_PATH: str = "backend/chroma_db"

    # PostgreSQL & Authentication settings
    DATABASE_URL: str
    JWT_SECRET_KEY: str
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60



    # Configuration to read from .env file
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encondig="utf-8",
        extra="ignore"  # Ignores extra variables in .env if not declared above
    )


settings = Settings()
