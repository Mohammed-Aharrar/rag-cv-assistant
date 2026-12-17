"""Contexte facultatif de profil et de projets, chargé depuis un fichier local."""

import json
from pathlib import Path

from config import ROOT_DIR


PORTFOLIO_FILE = ROOT_DIR / "data" / "portfolio.local.json"


def _load_portfolio() -> tuple[str, dict[str, dict[str, str]]]:
    try:
        contents = PORTFOLIO_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "", {}

    data = json.loads(contents)
    return data.get("profile", "").strip(), data.get("projects_by_source", {})


def get_project_metadata(source: str) -> dict[str, str]:
    """Retourne les métadonnées de projet d'un fichier, avec un repli lisible."""
    _, projects_by_source = _load_portfolio()
    metadata = projects_by_source.get(source)
    if metadata:
        return metadata.copy()

    return {
        "project": Path(source).stem,
        "category": "Projet documenté",
        "technologies": "Non précisées",
        "summary": "Informations disponibles dans le document indexé.",
    }


def format_portfolio_context() -> str:
    """Contexte concis fourni au LLM en complément des passages récupérés."""
    profile, projects_by_source = _load_portfolio()
    projects = "\n".join(
        f"- {item['project']} ({item['category']}) : {item['summary']} Technologies : {item['technologies']}."
        for item in projects_by_source.values()
    )
    sections = [profile] if profile else []
    if projects:
        sections.append(f"Projets de référence :\n{projects}")
    return "\n\n".join(sections)
