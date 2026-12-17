from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from config import (
    PDF_DIR,
    MARKDOWN_DIR,
    FAISS_DB_DIR,
    FAISS_INDEX_NAME,
)
from chunking import extract_pdf_section, split_documents_structured, split_markdown_by_headers
from embeddings import get_embeddings
from portfolio_context import get_project_metadata
from text_cleaning import clean_pdf_text, clean_markdown_text


def load_pdf_documents() -> list[Document]:
    """
    Charge tous les fichiers PDF depuis data/documents/pdf.
    Chaque page devient un Document LangChain.
    """
    documents: list[Document] = []

    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))

    for pdf_file in pdf_files:
        loader = PyPDFLoader(str(pdf_file))
        pages = loader.load()
        source = str(pdf_file.relative_to(PDF_DIR))
        project_metadata = get_project_metadata(source)
        current_section = "Document"

        for page in pages:
            current_section = extract_pdf_section(page.page_content, current_section)
            page.page_content = clean_pdf_text(page.page_content)
            page.metadata.update(
                {
                    "source": source,
                    "file_type": "pdf",
                    "section": current_section,
                    **project_metadata,
                }
            )

        documents.extend(pages)

    return documents


def load_markdown_documents() -> list[Document]:
    """
    Charge tous les fichiers Markdown depuis data/documents/markdown.
    Chaque fichier Markdown devient un Document LangChain.
    """
    documents: list[Document] = []

    markdown_files = sorted(MARKDOWN_DIR.rglob("*.md"))

    for markdown_file in markdown_files:
        text = markdown_file.read_text(encoding="utf-8")
        text = clean_markdown_text(text)

        source = str(markdown_file.relative_to(MARKDOWN_DIR))
        document = Document(
            page_content=text,
            metadata={
                "source": source,
                "file_type": "markdown",
                **get_project_metadata(source),
            },
        )

        documents.extend(split_markdown_by_headers(document))

    return documents


def load_documents() -> list[Document]:
    """
    Charge les PDF et les Markdown.
    """
    documents = []
    documents.extend(load_pdf_documents())
    documents.extend(load_markdown_documents())

    if not documents:
        raise FileNotFoundError(
            "Aucun document trouvé. Ajoute des PDF dans data/documents/pdf "
            "ou des README.md dans data/documents/markdown."
        )

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Découpe les documents par section et crée des chunks parent/enfant."""
    return split_documents_structured(documents)


def build_faiss_index(chunks: list[Document]) -> FAISS:
    """
    Crée un index FAISS à partir des chunks et le sauvegarde localement.
    """
    embeddings = get_embeddings()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    FAISS_DB_DIR.mkdir(parents=True, exist_ok=True)

    vector_store.save_local(
        folder_path=str(FAISS_DB_DIR),
        index_name=FAISS_INDEX_NAME,
    )

    return vector_store


def main() -> None:
    print("Chargement des documents PDF et Markdown...")
    documents = load_documents()
    print(f"{len(documents)} documents/pages chargés.")

    print("Découpage en chunks...")
    chunks = split_documents(documents)
    print(f"{len(chunks)} chunks créés.")

    print("Création et sauvegarde de l'index FAISS...")
    build_faiss_index(chunks)

    print(f"Index FAISS sauvegardé dans : {FAISS_DB_DIR}")


if __name__ == "__main__":
    main()
