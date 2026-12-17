"""Reranking local des passages récupérés par la recherche hybride."""

import json
import re

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _parse_ranking(response_text: str, document_count: int) -> list[int]:
    """Extrait une liste d'identifiants classés depuis la réponse JSON du modèle."""
    match = JSON_BLOCK_RE.search(response_text)
    if match:
        response_text = match.group(1)

    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError:
        return []

    ranking = payload.get("ranking", []) if isinstance(payload, dict) else payload
    if not isinstance(ranking, list):
        return []

    ranked_ids = []
    for item in ranking:
        value = item.get("id") if isinstance(item, dict) else item
        if isinstance(value, int) and 1 <= value <= document_count and value not in ranked_ids:
            ranked_ids.append(value)
    return ranked_ids


def _format_candidates(documents: list[Document], max_chars: int) -> str:
    """Produit une représentation bornée des chunks pour le prompt du reranker."""
    parts = []
    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "source inconnue")
        page = document.metadata.get("page")
        location = f", page {page}" if page is not None else ""
        content = document.page_content[:max_chars].strip()
        parts.append(f"[Document {index} | {source}{location}]\n{content}")
    return "\n\n".join(parts)


def rerank_documents(
    question: str,
    documents: list[Document],
    model: str,
    top_k: int,
    max_chars_per_document: int,
) -> list[Document]:
    """Classe les chunks par pertinence avec le LLM local, sans générer de réponse."""
    if len(documents) <= top_k:
        return documents

    prompt = ChatPromptTemplate.from_template(
        """
Tu es un reranker pour un système RAG. Classe les documents selon leur capacité à
répondre directement à la question. Ne réponds pas à la question et n'invente rien.

Question :
{question}

Documents :
{documents}

Retourne uniquement ce JSON, sans texte additionnel. Les identifiants doivent être
classés du plus pertinent au moins pertinent :
{{"ranking": [{{"id": 2}}, {{"id": 1}}]}}
"""
    )
    llm = ChatOllama(model=model, temperature=0, format="json")
    response = (prompt | llm).invoke(
        {
            "question": question,
            "documents": _format_candidates(documents, max_chars_per_document),
        }
    )
    ranked_ids = _parse_ranking(str(response.content), len(documents))

    # Si le modèle fournit une réponse incomplète, on garde l'ordre RRF pour le reste.
    ranked_documents = [documents[index - 1] for index in ranked_ids]
    ranked_documents.extend(
        document
        for index, document in enumerate(documents, start=1)
        if index not in ranked_ids
    )
    return ranked_documents[:top_k]
