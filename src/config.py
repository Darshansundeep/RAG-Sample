import json
import logging
import os
import tempfile
from dataclasses import dataclass, field, asdict
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class LLMSettings:
    api_key: str = ""
    model_endpoint: str = "https://api.openai.com/v1"
    model_name: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: int = 2048


@dataclass
class EmbeddingSettings:
    provider: str = "huggingface"
    model_name: str = "all-MiniLM-L6-v2"
    api_key: str = ""
    endpoint: str = ""


@dataclass
class RAGSettings:
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    score_threshold: float = 0.3


@dataclass
class AppConfig:
    llm: LLMSettings = field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    rag: RAGSettings = field(default_factory=RAGSettings)


SETTINGS_FILE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "settings.json"
)
UPLOAD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "uploaded_docs"
)
CHROMA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "chroma_db"
)


def ensure_dirs():
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(CHROMA_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)


def save_settings(config: AppConfig):
    """Atomically write settings to disk to prevent corruption on partial writes."""
    ensure_dirs()
    data = asdict(config)
    settings_dir = os.path.dirname(SETTINGS_FILE)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=settings_dir, suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, SETTINGS_FILE)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def load_settings() -> AppConfig:
    ensure_dirs()
    config = AppConfig()

    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r") as f:
                data = json.load(f)
            llm_data = data.get("llm", {})
            emb_data = data.get("embedding", {})
            rag_data = data.get("rag", {})
            config = AppConfig(
                llm=LLMSettings(
                    **{
                        k: v
                        for k, v in llm_data.items()
                        if k in LLMSettings.__dataclass_fields__
                    }
                ),
                embedding=EmbeddingSettings(
                    **{
                        k: v
                        for k, v in emb_data.items()
                        if k in EmbeddingSettings.__dataclass_fields__
                    }
                ),
                rag=RAGSettings(
                    **{
                        k: v
                        for k, v in rag_data.items()
                        if k in RAGSettings.__dataclass_fields__
                    }
                ),
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning("Failed to load settings.json, using defaults: %s", e)

    # Allow environment variable to provide the LLM API key
    env_api_key = os.environ.get("OPENAI_API_KEY", "")
    if env_api_key and not config.llm.api_key:
        config.llm.api_key = env_api_key

    return config
