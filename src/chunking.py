"""Découpage structuré des documents pour l'index RAG."""

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CONTEXT_WINDOW_CHARS,
    PARENT_CHUNK_OVERLAP,
    PARENT_CHUNK_SIZE,
)


CHAPTER_RE = re.compile(r"^(?:chapitre|chapter)\s+\d+[\s.:\-]+(.+)$", re.IGNORECASE)
NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+){0,3}[.)]?\s+(.{3,100})$")
MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def extract_pdf_section(raw_text: str, previous_section: str = "Document") -> str:
    """Déduit le dernier titre de section détectable dans une page PDF."""
    for raw_line in raw_text.splitlines():
        line = " ".join(raw_line.split())
        if not line or len(line) > 120:
            continue

        chapter_match = CHAPTER_RE.match(line)
        if chapter_match:
            return line

        numbered_match = NUMBERED_HEADING_RE.match(line)
        if numbered_match:
            return line

    return previous_section


def split_markdown_by_headers(document: Document) -> list[Document]:
    """Crée un document par section Markdown en conservant son titre en métadonnée."""
    sections: list[Document] = []
    current_section = "Document"
    buffer: list[str] = []

    def flush() -> None:
        content = "\n".join(buffer).strip()
        if content:
            metadata = document.metadata.copy()
            metadata["section"] = current_section
            sections.append(Document(page_content=content, metadata=metadata))

    for line in document.page_content.splitlines():
        heading_match = MARKDOWN_HEADING_RE.match(line)
        if heading_match:
            flush()
            buffer = [line]
            current_section = heading_match.group(2).strip()
        else:
            buffer.append(line)

    flush()
    return sections or [document]


def _context_header(metadata: dict) -> str:
    source = metadata.get("source", "source inconnue")
    project = metadata.get("project", source)
    section = metadata.get("section", "Document")
    page = metadata.get("page")
    location = f" | page {page + 1}" if isinstance(page, int) else ""
    return f"Projet : {project}\nSection : {section}\nSource : {source}{location}"


def split_documents_structured(documents: list[Document]) -> list[Document]:
    """Produit des chunks enfants enrichis avec leur projet, section et parent."""
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=PARENT_CHUNK_SIZE,
        chunk_overlap=PARENT_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Document] = []

    for document_index, document in enumerate(documents):
        parent_documents = parent_splitter.split_documents([document])
        for parent_index, parent in enumerate(parent_documents):
            parent_id = f"{document.metadata.get('source', 'document')}:{document.metadata.get('page', document_index)}:{parent_index}"
            child_documents = child_splitter.split_documents([parent])
            raw_children = [child.page_content.strip() for child in child_documents]
            parent_content = parent.page_content.strip()

            for child_index, (child, raw_content) in enumerate(zip(child_documents, raw_children)):
                metadata = document.metadata.copy()
                metadata.update(
                    {
                        "parent_id": parent_id,
                        "chunk_id": f"{parent_id}:child:{child_index}",
                        "chunk_index": child_index,
                        "chunk_count": len(child_documents),
                        "parent_content": parent_content,
                        "previous_chunk_preview": raw_children[child_index - 1][-CONTEXT_WINDOW_CHARS:]
                        if child_index > 0
                        else "",
                        "next_chunk_preview": raw_children[child_index + 1][:CONTEXT_WINDOW_CHARS]
                        if child_index + 1 < len(raw_children)
                        else "",
                    }
                )
                child.page_content = f"{_context_header(metadata)}\n\n{raw_content}"
                child.metadata = metadata
                chunks.append(child)

    return chunks
