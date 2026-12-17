"""Recherche lexicale BM25 et fusion de résultats pour la recherche hybride."""

import math
import re
from collections import Counter
from hashlib import sha256

from langchain_core.documents import Document


TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Découpe un texte en mots, en conservant les caractères accentués."""
    return TOKEN_RE.findall(text.lower())


def searchable_text(document: Document) -> str:
    """Inclut les métadonnées utiles à la recherche lexicale, notamment le nom du fichier."""
    source = str(document.metadata.get("source", ""))
    file_type = str(document.metadata.get("file_type", ""))
    return f"{source} {file_type} {document.page_content}"


class SimpleBM25:
    """Index BM25 léger, suffisant pour un corpus local de documents."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.tokenized_documents = [tokenize(searchable_text(doc)) for doc in documents]
        self.document_frequency = Counter(
            token
            for tokens in self.tokenized_documents
            for token in set(tokens)
        )
        self.average_document_length = (
            sum(map(len, self.tokenized_documents)) / len(self.documents)
            if self.documents
            else 0
        )

    def _score(self, query_tokens: list[str], document_index: int) -> float:
        tokens = self.tokenized_documents[document_index]
        term_frequency = Counter(tokens)
        document_length = len(tokens)
        score = 0.0

        for token in query_tokens:
            frequency = term_frequency.get(token, 0)
            if not frequency:
                continue

            df = self.document_frequency[token]
            idf = math.log(1 + (len(self.documents) - df + 0.5) / (df + 0.5))
            normalization = 1 - self.b + self.b * document_length / self.average_document_length
            score += idf * frequency * (self.k1 + 1) / (frequency + self.k1 * normalization)

        return score

    def get_relevant_documents(self, query: str, k: int) -> list[Document]:
        query_tokens = tokenize(query)
        if not query_tokens or not self.documents:
            return []

        scored_indices = sorted(
            (
                (index, self._score(query_tokens, index))
                for index in range(len(self.documents))
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        return [
            self.documents[index]
            for index, score in scored_indices[:k]
            if score > 0
        ]


def document_key(document: Document) -> str:
    """Identifiant stable d'un chunk pour éviter les doublons lors de la fusion."""
    content_hash = sha256(document.page_content.encode("utf-8")).hexdigest()
    return f"{document.metadata.get('source', '')}|{document.metadata.get('page', '')}|{content_hash}"


def get_vector_store_documents(vector_store) -> list[Document]:
    """Récupère les documents de FAISS via les interfaces publiques de LangChain."""
    documents = []
    for document_id in vector_store.index_to_docstore_id.values():
        document = vector_store.docstore.search(document_id)
        if isinstance(document, Document):
            documents.append(document)
    return documents


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    k: int,
    rrf_constant: int = 60,
) -> list[Document]:
    """Fusionne plusieurs listes classées avec Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    documents: dict[str, Document] = {}

    for ranked_documents in ranked_lists:
        for rank, document in enumerate(ranked_documents, start=1):
            key = document_key(document)
            scores[key] = scores.get(key, 0.0) + 1 / (rrf_constant + rank)
            documents[key] = document

    ranked_keys = sorted(scores, key=scores.get, reverse=True)
    return [documents[key] for key in ranked_keys[:k]]


def hybrid_search(
    query: str,
    vector_store,
    k: int,
    candidate_k: int | None = None,
) -> list[Document]:
    """Combine recherche vectorielle et BM25, puis fusionne leurs résultats."""
    candidate_k = max(candidate_k or 15, k)
    vector_documents = vector_store.similarity_search(query, k=candidate_k)
    all_documents = get_vector_store_documents(vector_store)
    lexical_documents = SimpleBM25(all_documents).get_relevant_documents(query, candidate_k)

    return reciprocal_rank_fusion(
        [vector_documents, lexical_documents],
        k=k,
    )
