import re
import unicodedata


ACCENT_REPLACEMENTS = {
    "´a": "á",
    "´e": "é",
    "´i": "í",
    "´o": "ó",
    "´u": "ú",
    "´A": "Á",
    "´E": "É",
    "´I": "Í",
    "´O": "Ó",
    "´U": "Ú",
    "`a": "à",
    "`e": "è",
    "`i": "ì",
    "`o": "ò",
    "`u": "ù",
    "`A": "À",
    "`E": "È",
    "`I": "Ì",
    "`O": "Ò",
    "`U": "Ù",
    "^a": "â",
    "^e": "ê",
    "^i": "î",
    "^o": "ô",
    "^u": "û",
    "^A": "Â",
    "^E": "Ê",
    "^I": "Î",
    "^O": "Ô",
    "^U": "Û",
    "¨a": "ä",
    "¨e": "ë",
    "¨i": "ï",
    "¨o": "ö",
    "¨u": "ü",
    "¨A": "Ä",
    "¨E": "Ë",
    "¨I": "Ï",
    "¨O": "Ö",
    "¨U": "Ü",
    "¸c": "ç",
    "¸C": "Ç",
}


def normalize_unicode(text: str) -> str:
    """
    Normalise les caractères Unicode.
    Exemple : é composé en deux caractères devient é en un seul caractère.
    """
    return unicodedata.normalize("NFC", text)


def repair_latex_pdf_accents(text: str) -> str:
    """
    Répare certains accents mal extraits depuis des PDF LaTeX.

    Exemples :
    pr´ ecieux -> précieux
    donn´ ees -> données
    Mots-cl´ es -> Mots-clés
    ´Ecole -> École
    """
    # Cas avec espace entre accent et lettre : pr´ ecieux -> précieux
    text = re.sub(r"´\s*e", "é", text)
    text = re.sub(r"´\s*a", "á", text)
    text = re.sub(r"´\s*i", "í", text)
    text = re.sub(r"´\s*o", "ó", text)
    text = re.sub(r"´\s*u", "ú", text)
    text = re.sub(r"´\s*E", "É", text)
    text = re.sub(r"´\s*A", "Á", text)
    text = re.sub(r"´\s*I", "Í", text)
    text = re.sub(r"´\s*O", "Ó", text)
    text = re.sub(r"´\s*U", "Ú", text)

    text = re.sub(r"`\s*e", "è", text)
    text = re.sub(r"`\s*a", "à", text)
    text = re.sub(r"`\s*i", "ì", text)
    text = re.sub(r"`\s*o", "ò", text)
    text = re.sub(r"`\s*u", "ù", text)
    text = re.sub(r"`\s*E", "È", text)
    text = re.sub(r"`\s*A", "À", text)

    text = re.sub(r"\^\s*e", "ê", text)
    text = re.sub(r"\^\s*a", "â", text)
    text = re.sub(r"\^\s*i", "î", text)
    text = re.sub(r"\^\s*o", "ô", text)
    text = re.sub(r"\^\s*u", "û", text)

    text = re.sub(r"¨\s*e", "ë", text)
    text = re.sub(r"¨\s*a", "ä", text)
    text = re.sub(r"¨\s*i", "ï", text)
    text = re.sub(r"¨\s*o", "ö", text)
    text = re.sub(r"¨\s*u", "ü", text)

    text = re.sub(r"¸\s*c", "ç", text)
    text = re.sub(r"¸\s*C", "Ç", text)

    # Cas sans espace : ´e -> é, ´E -> É, etc.
    for bad, good in ACCENT_REPLACEMENTS.items():
        text = text.replace(bad, good)

    return text


def clean_pdf_text(text: str) -> str:
    """
    Nettoyage spécifique aux textes extraits de PDF LaTeX :
    - normalisation Unicode ;
    - réparation d'accents LaTeX/PDF mal extraits ;
    - correction des mots coupés par césure ;
    - remplacement des retours ligne artificiels par des espaces ;
    - conservation des vrais paragraphes.
    """
    text = normalize_unicode(text)
    text = repair_latex_pdf_accents(text)

    # appren-\ntissage -> apprentissage
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Les PDF contiennent souvent un retour ligne à la fin de chaque ligne visuelle.
    # On remplace les retours ligne simples par des espaces.
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    # Nettoyage des espaces multiples
    text = re.sub(r"[ \t]+", " ", text)

    # Nettoyage des espaces avant ponctuation
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)

    # Nettoyage des paragraphes trop espacés
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_markdown_text(text: str) -> str:
    """
    Nettoyage spécifique aux fichiers Markdown :
    - normalisation Unicode ;
    - suppression des images Markdown ;
    - conversion des liens Markdown en texte lisible ;
    - conservation de la structure générale du README.
    """
    text = normalize_unicode(text)

    # Supprime les images Markdown : ![alt](image.png)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)

    # Convertit les liens Markdown : [texte](url) -> texte
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Nettoie les espaces sans détruire la structure Markdown
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
