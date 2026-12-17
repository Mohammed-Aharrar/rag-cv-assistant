# RAG CV Assistant

Assistant local pour interroger des rapports PDF et des README de projets. L’application répond en français et affiche les extraits retrouvés dans Streamlit.

## Démarrage

Prérequis : Python 3.10 ou supérieur, Poetry et Ollama.

Depuis la racine du projet, installez les dépendances et téléchargez les modèles configurés dans [`src/config.py`](src/config.py).

```bash
poetry install
ollama pull llama3.1:latest
ollama pull qwen3-embedding:0.6b
```

## Ajouter les documents et construire l’index

À partir d’un nouveau clone, créez les dossiers et copiez au moins un PDF ou un fichier Markdown. Adaptez les chemins d’exemple à vos fichiers.

```bash
mkdir -p data/documents/pdf data/documents/markdown
cp /chemin/vers/rapport.pdf data/documents/pdf/
cp /chemin/vers/README.md data/documents/markdown/mon-projet.md
poetry run python src/ingest.py
```

L’ingestion parcourt aussi les sous-dossiers et enregistre l’index dans `db/faiss/`. Relancez-la après tout ajout, modification ou retrait de document, ou après un changement de modèle d’embeddings. Git ignore les documents et l’index.

## Lancer l’application

```bash
PYTHONPATH=src poetry run streamlit run src/app.py
```

Essayez par exemple : « Quelles technologies sont utilisées et quel rôle joue chacune ? »

## Fonctionnement

1. L’ingestion extrait le texte puis découpe les pages PDF et les sections Markdown en passages parents et enfants. `qwen3-embedding:0.6b` encode les passages enfants, indexés dans FAISS.
2. La recherche combine la similarité vectorielle et les mots-clés avec BM25. `llama3.1:latest` reclasse les résultats, puis rédige la réponse à partir des passages parents et du profil local lorsqu’il est disponible.
3. Streamlit affiche les passages enfants retrouvés, avec le fichier et la page pour les PDF.

Les PDF numérisés doivent déjà contenir une couche de texte. Le projet n’effectue pas d’OCR.

## Profil local facultatif

Pour ajouter un profil et des résumés de projets, créez `data/portfolio.local.json`. Git ignore ce fichier. Sans profil, les réponses s’appuient sur les documents indexés.

```json
{
  "profile": "Présentation à utiliser dans les réponses.",
  "projects_by_source": {
    "rapport.pdf": {
      "project": "Nom du projet",
      "category": "Data Engineering",
      "technologies": "Python",
      "summary": "Résumé du projet."
    }
  }
}
```

Les clés de `projects_by_source` sont les chemins relatifs au dossier PDF ou Markdown. Par exemple, utilisez `rapport.pdf` pour le PDF ci-dessus et `mon-projet.md` pour le README renommé. Relancez l’ingestion pour mettre à jour les métadonnées des documents dans l’index.

## Tests

```bash
PYTHONPATH=src poetry run python -m unittest discover -s tests
```
