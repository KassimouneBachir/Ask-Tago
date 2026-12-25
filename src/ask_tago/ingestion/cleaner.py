"""Nettoyage et normalisation canonique du texte juridique extrait."""

from __future__ import annotations

import re
import unicodedata

from ask_tago.config import CleaningConfig

# Caractères de contrôle non imprimables (hors \n et \t)
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Césure de fin de ligne : "dispo-\nsitions" -> "dispositions"
HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-zÀ-ÿ])-\s*\n\s*([a-zà-ÿ])")
# Lignes composées uniquement d'un numéro de page ("12", "- 12 -", "Page 4 sur 47")
PAGE_NUM_LINE_RE = re.compile(
    r"^\s*(?:[-–—]?\s*\d{1,4}\s*[-–—]?|Page\s+\d+\s+(?:sur|de|/)\s+\d+)\s*$",
    re.IGNORECASE,
)
# Espaces multiples horizontaux
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
# Plus de deux sauts de ligne consécutifs
EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
# Artefact OCR spécifique observé sur AUDCIF 2017 ("unifOrme", "drOit", "cOmptable")
OCR_MIXED_O_RE = re.compile(r"\b([a-zà-ÿ]+)O([a-zà-ÿ]+)\b")


def is_cmap_corrupted(text: str, threshold: float = 0.25) -> bool:
    """Détecte une table ToUnicode CMap corrompue (ex. Règlement UEMOA 09/2001).

    Un texte français valide contient majoritairement des lettres alphabétiques
    et espaces ; une CMap décalée produit une proportion anormale de symboles
    de contrôle ou de ponctuation isolée.
    """
    sample = text.strip()
    if len(sample) < 100:
        return False
    suspicious = sum(
        1
        for ch in sample
        if (ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
        or ch in ("*", "(", ")", "/", "$", "&", "#", "@", "%")
    )
    return (suspicious / len(sample)) > threshold


def clean_legal_text(raw_text: str, cfg: CleaningConfig) -> str:
    """Applique la chaîne de normalisation déterministe sur une page ou un document."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    if cfg.unicode_form:
        text = unicodedata.normalize(cfg.unicode_form, text)

    # Supprime les caractères de contrôle et normalise les espaces insécables
    text = CONTROL_CHARS_RE.sub("", text)
    text = text.replace("\u00a0", " ").replace("\u202f", " ")

    if cfg.fix_hyphenation:
        text = HYPHEN_LINEBREAK_RE.sub(r"\1\2", text)

    if cfg.repair_ocr_mixed_case:
        text = OCR_MIXED_O_RE.sub(r"\1o\2", text)

    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        if cfg.strip_page_numbers and PAGE_NUM_LINE_RE.match(line):
            continue
        if cfg.normalize_whitespace:
            line = MULTI_SPACE_RE.sub(" ", line).rstrip()
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    if cfg.normalize_whitespace:
        text = EXCESS_NEWLINES_RE.sub("\n\n", text)

    return text.strip()
