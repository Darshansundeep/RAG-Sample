import logging
import time
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from src.vector_store import VectorStore
from src.llm_manager import get_llm

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    answer: str
    sources: List[Dict[str, Any]]
    query: str


RAG_PROMPT = """You are a helpful assistant that answers questions based on the provided context from uploaded documents.

INSTRUCTIONS:
- Answer the question using ONLY the provided context.
- If the context doesn't contain enough information to answer the question, say "I don't have enough information from the uploaded documents to answer this question."
- Be detailed and thorough in your answer.
- When referencing information, mention the source document and section.
- Do not make up information that is not in the context.

CONTEXT FROM UPLOADED DOCUMENTS:
{context}

QUESTION: {question}

ANSWER:"""


def _invoke_with_retry(llm, prompt: str, max_retries: int = 3):
    """Invoke LLM with exponential backoff retry on transient errors."""
    for attempt in range(max_retries):
        try:
            return llm.invoke(prompt)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt
            logger.warning(
                "LLM call failed (attempt %d/%d), retrying in %ds: %s",
                attempt + 1, max_retries, wait, e,
            )
            time.sleep(wait)


class RAGEngine:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self._llm = None

    def configure_llm(
        self,
        api_key: str,
        model_endpoint: str,
        model_name: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ):
        self._llm = get_llm(
            api_key=api_key,
            model_endpoint=model_endpoint,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def query(
        self,
        question: str,
        top_k: int = 5,
        score_threshold: float = 0.3,
    ) -> RAGResponse:
        if self._llm is None:
            raise RuntimeError(
                "LLM not configured. Please configure LLM settings first."
            )
        if self.vector_store.get_document_count() == 0:
            return RAGResponse(
                answer="No documents have been uploaded yet. Please upload documents first.",
                sources=[],
                query=question,
            )

        search_results = self.vector_store.search(question, top_k=top_k)

        filtered_results = [r for r in search_results if r["score"] >= score_threshold]

        if not filtered_results:
            if search_results:
                best_score = max(r["score"] for r in search_results)
                return RAGResponse(
                    answer=(
                        "I found some potentially relevant information but with low confidence "
                        f"(best score: {best_score:.2f}, threshold: {score_threshold:.2f}). "
                        "The documents may not contain a direct answer to your question. "
                        "Try rephrasing your query or lowering the similarity threshold."
                    ),
                    sources=[],
                    query=question,
                )
            return RAGResponse(
                answer="No relevant information found in the uploaded documents for your query.",
                sources=[],
                query=question,
            )

        context_parts = []
        for idx, result in enumerate(filtered_results, 1):
            meta = result["metadata"]
            source_file = meta.get("source_file", "Unknown")
            source_section = meta.get("source_section", "Unknown")
            context_parts.append(
                f"[Source {idx}: Document='{source_file}', Section='{source_section}', "
                f"Relevance Score={result['score']:.3f}]\n"
                f"{result['content']}\n"
            )
        context = "\n---\n".join(context_parts)

        prompt = RAG_PROMPT.format(context=context, question=question)
        response = _invoke_with_retry(self._llm, prompt)
        answer = response.content

        sources = []
        seen = set()
        for result in filtered_results:
            meta = result["metadata"]
            key = (meta.get("source_file", ""), meta.get("source_section", ""))
            if key not in seen:
                seen.add(key)
                sources.append(
                    {
                        "document": meta.get("source_file", "Unknown"),
                        "section": meta.get("source_section", "Unknown"),
                        "score": round(result["score"], 4),
                    }
                )

        return RAGResponse(answer=answer, sources=sources, query=question)
