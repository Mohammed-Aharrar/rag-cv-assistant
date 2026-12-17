from langchain_ollama import OllamaEmbeddings

from config import OLLAMA_EMBEDDING_MODEL


def get_embeddings() -> OllamaEmbeddings:
    """
    Retourne le modèle d'embeddings local via Ollama.

    Le modèle doit être disponible localement avec :
        ollama pull nomic-embed-text
    """
    return OllamaEmbeddings(
        model=OLLAMA_EMBEDDING_MODEL,
    )
