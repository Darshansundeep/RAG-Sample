import os
import uuid
from typing import List, Dict, Any
from dataclasses import dataclass

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
)


@dataclass
class DocumentChunk:
    chunk_id: str
    content: str
    metadata: Dict[str, Any]


class DocumentProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _get_loader(self, file_path: str):
        ext = os.path.splitext(file_path)[1].lower()
        loaders = {
            ".pdf": PyPDFLoader,
            ".docx": Docx2txtLoader,
            ".doc": Docx2txtLoader,
            ".txt": TextLoader,
            ".csv": CSVLoader,
        }
        loader_cls = loaders.get(ext)
        if not loader_cls:
            raise ValueError(
                f"Unsupported file format: {ext}. Supported: {list(loaders.keys())}"
            )
        if ext == ".txt":
            return loader_cls(file_path, encoding="utf-8")
        return loader_cls(file_path)

    def process_document(self, file_path: str) -> List[DocumentChunk]:
        filename = os.path.basename(file_path)
        loader = self._get_loader(file_path)
        docs = loader.load()

        chunks = []
        for doc_idx, doc in enumerate(docs):
            source_section = f"Page/Section {doc_idx + 1}"
            if hasattr(doc, "metadata") and doc.metadata:
                if "page" in doc.metadata:
                    source_section = f"Page {doc.metadata['page'] + 1}"
                elif "source" in doc.metadata and "row" in doc.metadata:
                    source_section = f"Row {doc.metadata.get('row', doc_idx + 1)}"

            split_texts = self.text_splitter.split_text(doc.page_content)
            for split_idx, text in enumerate(split_texts):
                section_label = source_section
                if len(split_texts) > 1:
                    section_label = (
                        f"{source_section}, Part {split_idx + 1}/{len(split_texts)}"
                    )

                chunks.append(
                    DocumentChunk(
                        chunk_id=str(uuid.uuid4()),
                        content=text,
                        metadata={
                            "source_file": filename,
                            "source_section": section_label,
                            "chunk_index": split_idx,
                            "total_chunks_in_section": len(split_texts),
                            "document_index": doc_idx,
                        },
                    )
                )
        return chunks

    def process_documents(self, file_paths: List[str]) -> List[DocumentChunk]:
        all_chunks = []
        for fp in file_paths:
            try:
                chunks = self.process_document(fp)
                all_chunks.extend(chunks)
            except Exception as e:
                raise RuntimeError(f"Error processing {os.path.basename(fp)}: {str(e)}")
        return all_chunks

    def update_settings(self, chunk_size: int, chunk_overlap: int):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
