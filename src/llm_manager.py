import logging
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)


def get_llm(
    api_key: str,
    model_endpoint: str,
    model_name: str,
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> BaseChatModel:
    if not api_key:
        raise ValueError(
            "An API key is required to use the LLM. "
            "Configure it in the LLM Settings panel."
        )
    return ChatOpenAI(
        openai_api_key=api_key,
        openai_api_base=model_endpoint,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def validate_llm(
    api_key: str,
    model_endpoint: str,
    model_name: str,
) -> dict:
    try:
        llm = get_llm(api_key, model_endpoint, model_name, temperature=0, max_tokens=10)
        response = llm.invoke("Say 'OK' and nothing else.")
        return {"valid": True, "response": response.content, "error": None}
    except Exception as e:
        logger.warning("LLM validation failed: %s", e)
        return {"valid": False, "response": None, "error": str(e)}
