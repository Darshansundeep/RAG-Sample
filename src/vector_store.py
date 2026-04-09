import logging
import chromadb
from typing import List, Optional, Dict, Any

from src.config import CHROMA_DIR
from src.document_processor import DocumentChunk
from src.embedding_manager import get_embedding_model

logger = logging.getLogger(__name__)

_chroma_client = None


def _get_shared_client() -> chromadb.ClientAPI:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _chroma_client


def reset_shared_client():
    global _chroma_client
    _chroma_client = None


COLLECTION_NAME = "rag_documents"


class VectorStore:
    def __init__(self):
        self._collection = None
        self._langchain_embeddings = None
        self._current_emb_provider = None
        self._current_emb_model = None
        self._current_emb_endpoint = None

    def initialize(
        self,
        embedding_provider: str,
        embedding_model: str,
        embedding_api_key: str = "",
        embedding_endpoint: str = "",
        force_clear: bool = False,
    ):
        model_changed = self._current_emb_provider is not None and (
            self._current_emb_provider != embedding_provider
            or self._current_emb_model != embedding_model
            or self._current_emb_endpoint != embedding_endpoint
        )

        self._langchain_embeddings = get_embedding_model(
            embedding_provider, embedding_model, embedding_api_key, embedding_endpoint
        )
        self._current_emb_provider = embedding_provider
        self._current_emb_model = embedding_model
        self._current_emb_endpoint = embedding_endpoint

        client = _get_shared_client()

        if model_changed or force_clear:
            try:
                client.delete_collection(COLLECTION_NAME)
                logger.info("Deleted existing collection '%s'", COLLECTION_NAME)
            except Exception as e:
                logger.warning("Could not delete collection '%s': %s", COLLECTION_NAME, e)

        self._collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        return self, model_changed

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self._langchain_embeddings.embed_documents(texts)

    def _embed_query(self, query: str) -> List[float]:
        return self._langchain_embeddings.embed_query(query)

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        if not chunks:
            return 0
        if self._collection is None:
            raise RuntimeError("VectorStore not initialized. Call initialize() first.")

        # Deduplicate files and delete existing entries before re-indexing
        files_to_delete = {c.metadata.get("source_file", "") for c in chunks if c.metadata.get("source_file")}
        for fname in files_to_delete:
            self.delete_document(fname)

        batch_size = 100
        added = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            ids = [c.chunk_id for c in batch]
            texts = [c.content for c in batch]
            embeddings = self._embed_texts(texts)
            metadatas = [c.metadata for c in batch]

            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            added += len(batch)
        logger.info("Added %d chunks to vector store", added)
        return added

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self._collection is None:
            raise RuntimeError("VectorStore not initialized. Call initialize() first.")

        count = self._collection.count()
        if count == 0:
            return []

        query_embedding = self._embed_query(query)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        if results and results["documents"] and results["documents"][0]:
            for idx in range(len(results["documents"][0])):
                distance = results["distances"][0][idx]
                similarity = 1 - distance
                search_results.append(
                    {
                        "content": results["documents"][0][idx],
                        "metadata": results["metadatas"][0][idx],
                        "score": similarity,
                        "distance": distance,
                    }
                )
        return search_results

    def delete_document(self, filename: str) -> int:
        if self._collection is None:
            return 0
        results = self._collection.get(
            where={"source_file": filename},
        )
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
            logger.info("Deleted %d chunks for '%s'", len(results["ids"]), filename)
            return len(results["ids"])
        return 0

    def get_document_list(self) -> List[str]:
        if self._collection is None:
            return []
        results = self._collection.get(include=["metadatas"])
        files = set()
        if results["metadatas"]:
            for meta in results["metadatas"]:
                if meta and "source_file" in meta:
                    files.add(meta["source_file"])
        return sorted(files)

    def get_document_count(self) -> int:
        if self._collection is None:
            return 0
        return self._collection.count()

    def clear_all(self):
        client = _get_shared_client()
        try:
            client.delete_collection(COLLECTION_NAME)
            logger.info("Cleared all data from collection '%s'", COLLECTION_NAME)
        except Exception as e:
            logger.warning("Could not delete collection during clear_all: %s", e)
        self._collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def langchain_embeddings(self):
        return self._langchain_embeddings
