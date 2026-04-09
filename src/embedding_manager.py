import logging
from typing import List
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


def get_embedding_model(
    provider: str, model_name: str, api_key: str = "", endpoint: str = ""
) -> Embeddings:
    provider = provider.lower().strip()

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        if not api_key:
            raise ValueError(
                "An API key is required for the 'openai' embedding provider. "
                "Set it in the Embedding Settings panel."
            )
        kwargs = {"model": model_name, "openai_api_key": api_key}
        if endpoint:
            kwargs["openai_api_base"] = endpoint
        return OpenAIEmbeddings(**kwargs)

    elif provider == "custom":
        from langchain_openai import OpenAIEmbeddings

        if not api_key:
            raise ValueError(
                "An API key is required for the 'custom' embedding provider. "
                "Set it in the Embedding Settings panel."
            )
        if not endpoint:
            raise ValueError(
                "An endpoint URL is required for the 'custom' embedding provider. "
                "Set it in the Embedding Settings panel."
            )
        kwargs = {"model": model_name, "openai_api_key": api_key, "openai_api_base": endpoint}
        return OpenAIEmbeddings(**kwargs)

    elif provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    else:
        raise ValueError(
            f"Unsupported embedding provider: '{provider}'. "
            f"Supported providers: 'openai', 'huggingface', 'custom'"
        )


def get_default_models(provider: str) -> List[str]:
    defaults = {
        "openai": [
            "text-embedding-3-small",
            "text-embedding-3-large",
            "text-embedding-ada-002",
        ],
        "huggingface": [
            "all-MiniLM-L6-v2",
            "all-mpnet-base-v2",
            "multi-qa-MiniLM-L6-cos-v1",
            "paraphrase-multilingual-MiniLM-L12-v2",
        ],
        "custom": [],
    }
    return defaults.get(provider.lower().strip(), [])


def validate_embedding_model(
    provider: str, model_name: str, api_key: str = "", endpoint: str = ""
) -> dict:
    try:
        model = get_embedding_model(provider, model_name, api_key, endpoint)
        result = model.embed_query("test")
        dim = len(result)
        return {"valid": True, "dimension": dim, "error": None}
    except Exception as e:
        logger.warning("Embedding model validation failed: %s", e)
        return {"valid": False, "dimension": None, "error": str(e)}
