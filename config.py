"""
Central configuration module for SupportPilot.

All environment variables, file paths, Gemini model settings, retry policies,
and RAG thresholds are defined here so every module reads from a single source
of truth.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Base directory of the SupportPilot project
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from SupportPilot/.env (does not override shell env vars)
load_dotenv(BASE_DIR / ".env", override=False)


class Config:
    """Application configuration loaded from environment variables."""

    # Base path
    BASE_DIR: Path = BASE_DIR

    # Application metadata
    APP_NAME: str = "SupportPilot"
    APP_SUBTITLE: str = "AI-Powered Customer Support Agent"
    COMPANY_NAME: str = "QuickCart"
    APP_VERSION: str = "1.0.0"

    # Flask settings
    SECRET_KEY: str = os.getenv("FLASK_SECRET_KEY", "supportpilot-local-dev-key-change-me")
    DEBUG: bool = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    HOST: str = os.getenv("FLASK_HOST", "127.0.0.1")
    PORT: int = int(os.getenv("FLASK_PORT", "5000"))

    # Gemini API settings (SINGLE SOURCE OF TRUTH for the model ID)
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL_ID: str = os.getenv("GEMINI_MODEL_ID", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    # Gemini 3.5 Flash-Lite supports thinking_level ("MINIMAL", "LOW", "MEDIUM", "HIGH").
    # Do NOT send temperature, top_p, top_k, frequency_penalty, or presence_penalty to 3.5 Flash-Lite.
    GEMINI_THINKING_LEVEL: str = os.getenv("GEMINI_THINKING_LEVEL", "MINIMAL").strip().upper()
    GEMINI_TIMEOUT_SECONDS: float = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))

    # Retry policy for transient errors and HTTP 429 rate limits (never retry endlessly)
    GEMINI_MAX_RETRIES: int = int(os.getenv("GEMINI_MAX_RETRIES", "3"))
    GEMINI_RETRY_BACKOFF_SECONDS: float = float(os.getenv("GEMINI_RETRY_BACKOFF_SECONDS", "1.5"))

    # Agent workflow settings
    MAX_TOOL_ROUNDS: int = int(os.getenv("MAX_TOOL_ROUNDS", "4"))
    MAX_HISTORY_MESSAGES: int = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))
    MAX_USER_MESSAGE_LENGTH: int = int(os.getenv("MAX_USER_MESSAGE_LENGTH", "2000"))

    # Paths for static seed data and knowledge base
    DATA_DIR: Path = BASE_DIR / "data"
    ORDERS_JSON_PATH: Path = DATA_DIR / "orders.json"
    FAQS_PATH: Path = DATA_DIR / "faqs.txt"
    POLICIES_PATH: Path = DATA_DIR / "policies.txt"

    # Persistent runtime storage (kept separate from seed data and ignored by Git)
    STORAGE_DIR: Path = BASE_DIR / "storage"
    DATABASE_PATH: Path = Path(os.getenv("DATABASE_PATH", str(STORAGE_DIR / "supportpilot.db")))
    CHROMA_DIR: Path = Path(os.getenv("CHROMA_DIR", str(STORAGE_DIR / "chroma_db")))
    CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "quickcart_knowledge_base")

    # RAG retrieval settings
    RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "4"))
    # Minimum cosine similarity score (0.0 to 1.0) required to consider KB info sufficient
    RAG_MIN_SIMILARITY: float = float(os.getenv("RAG_MIN_SIMILARITY", "0.18"))

    @classmethod
    def has_api_key(cls) -> bool:
        """Return True if a non-placeholder Gemini API key is configured."""
        key = os.getenv("GEMINI_API_KEY", cls.GEMINI_API_KEY).strip()
        if not key:
            return False
        lower = key.lower()
        placeholders = ("your_gemini_api_key", "replace_with", "insert_key", "example", "xxx")
        return not any(token in lower for token in placeholders)

    @classmethod
    def get_api_key(cls) -> str:
        """Read the current Gemini API key dynamically from env or default."""
        return os.getenv("GEMINI_API_KEY", cls.GEMINI_API_KEY).strip()

    @classmethod
    def ensure_directories(cls) -> None:
        """Ensure runtime storage directories exist."""
        cls.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        cls.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
        cls.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
