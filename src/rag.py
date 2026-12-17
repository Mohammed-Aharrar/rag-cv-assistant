from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from config import (
    FAISS_DB_DIR,
    FAISS_INDEX_NAME,
    OLLAMA_LLM_MODEL,
    RETRIEVAL_K,
    HYBRID_CANDIDATE_K,
    RERANK_CANDIDATE_K,
    RERANK_MAX_CHARS_PER_DOCUMENT,
    RERANKER_MODEL,
)
from embeddings import get_embeddings
from hybrid_search import hybrid_search
from portfolio_context import format_portfolio_context
from reranker import rerank_documents


def load_vector_store() -> FAISS:
    """
    Charge l'index FAISS sauvegardé localement.
    """
    embeddings = get_embeddings()

    return FAISS.load_local(
        folder_path=str(FAISS_DB_DIR),
        embeddings=embeddings,
        index_name=FAISS_INDEX_NAME,
        allow_dangerous_deserialization=True,
    )


def retrieve_documents(question: str, k: int = RETRIEVAL_K) -> list[Document]:
    """
    Récupère les k chunks les plus pertinents pour une question.
    """
    vector_store = load_vector_store()

    hybrid_documents = hybrid_search(
        query=question,
        vector_store=vector_store,
        k=max(k, RERANK_CANDIDATE_K),
        candidate_k=HYBRID_CANDIDATE_K,
    )
    return rerank_documents(
        question=question,
        documents=hybrid_documents,
        model=RERANKER_MODEL,
        top_k=k,
        max_chars_per_document=RERANK_MAX_CHARS_PER_DOCUMENT,
    )


def format_context(documents: list[Document]) -> str:
    """
    Transforme les documents récupérés en contexte lisible pour le LLM.
    """
    context_parts = []
    seen_parents = set()

    for i, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "source inconnue")
        file_type = doc.metadata.get("file_type", "type inconnu")
        page = doc.metadata.get("page", None)
        project = doc.metadata.get("project", "projet inconnu")
        section = doc.metadata.get("section", "section inconnue")

        if page is not None:
            header = f"[Source {i} | {file_type} | {source} | page {page + 1} | projet : {project} | section : {section}]"
        else:
            header = f"[Source {i} | {file_type} | {source} | projet : {project} | section : {section}]"

        parent_id = doc.metadata.get("parent_id")
        if parent_id and parent_id in seen_parents:
            continue
        seen_parents.add(parent_id)
        content = doc.metadata.get("parent_content", doc.page_content)
        context_parts.append(f"{header}\n{content}")

    return "\n\n".join(context_parts)


def generate_answer(question: str) -> tuple[str, list[Document]]:
    """
    Pipeline RAG :
    question -> retrieval -> contexte -> génération avec LLM local.
    """
    documents = retrieve_documents(question)
    context = format_context(documents)

    prompt = ChatPromptTemplate.from_template(
        """
Tu es un assistant RAG spécialisé dans l'analyse de documents de projets.

Tu dois répondre uniquement à partir du contexte fourni.
Si le contexte ne contient pas l'information demandée, dis clairement :
"Je ne trouve pas cette information dans les documents fournis."

Réponds en français, de manière claire et structurée.

Le contexte de profil et de projets sert à clarifier le nom, le domaine et les
technologies des projets. Les passages récupérés restent la source prioritaire pour
les détails factuels. N'invente pas d'information absente des deux contextes.

Question :
{question}

Contexte de profil et projets :
{portfolio_context}

Contexte :
{context}

Réponse :
"""
    )

    llm = ChatOllama(
        model=OLLAMA_LLM_MODEL,
        temperature=0,
    )

    chain = prompt | llm

    response = chain.invoke(
        {
            "question": question,
            "portfolio_context": format_portfolio_context(),
            "context": context,
        }
    )

    return response.content, documents
