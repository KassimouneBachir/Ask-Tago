"""Découpage tabulaire dédié au Tarif Extérieur Commun (TEC SH2022 UEMOA/CEDEAO)."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from ask_tago.chunking.legal_splitter import (
    _split_oversized_unit,
    estimate_tokens,
    parse_frontmatter_and_pages,
)
from ask_tago.chunking.schemas import LegalChunk

# Position SH à 4 chiffres (ex. "84.29") ou sous-position à 6-10 chiffres (ex. "8429.52.00.00")
HS4_EXACT_RE = re.compile(r"(?<![\d.])(\d{2}\.\d{2})(?![\d.])")
HS10_PREFIX_RE = re.compile(r"(?<![\d.])(\d{2})(\d{2})\.\d{2}(?:\.\d{2}){0,2}(?![\d.])")
# Uniquement les vrais en-têtes de chapitre en début de ligne (évite les renvois "du Chapitre 54.")
CHAPITRE_TEC_RE = re.compile(
    r"^\s*(Chapitre\s+(\d{1,2})\s*[:\-–—]\s*[^\n|]{1,100})$",
    re.IGNORECASE,
)
TARIFF_HEADER = "| N° de position | N.T.S. | Désignation des marchandises | US | DD | RS | PCS | PC |"


def extract_hs4_heading(line: str) -> Optional[str]:
    """Extrait la position SH à 4 chiffres ('XX.YY') sans faux positif sur les sous-positions."""
    if line.startswith("|") and line.count("|") >= 3:
        parts = [cell.strip() for cell in line.split("|")]
        # Priorité aux 2 premières colonnes de données : N° de position puis N.T.S.
        candidates = [parts[1], parts[2]]
    else:
        candidates = [line[:32]]
    for candidate in candidates:
        if not candidate:
            continue
        m10 = HS10_PREFIX_RE.search(candidate)
        if m10:
            return f"{m10.group(1)}.{m10.group(2)}"
        m4 = HS4_EXACT_RE.search(candidate)
        if m4:
            return m4.group(1)
    return None


def split_tariff_markdown(
    md_text: str,
    max_tokens: int = 750,
) -> Tuple[List[LegalChunk], str]:
    """Regroupe les lignes du TEC SH2022 par position SH à 4 chiffres avec en-tête répété."""
    meta, pages = parse_frontmatter_and_pages(md_text)
    doc_id = meta.get("doc_id", "tec_sh2022")
    domain = meta.get("domain", "douanes_uemoa")
    jurisdiction = meta.get("jurisdiction", "UEMOA")
    title = meta.get("title", "Tarif Extérieur Commun (TEC SH2022)")
    raw_year = meta.get("effective_year", "2022")
    year = int(raw_year) if raw_year.isdigit() else 2022
    status = meta.get("status", "active")

    chunks: List[LegalChunk] = []
    cur_chapitre = "Nomenclature TEC SH2022"
    cur_chapitre_num: Optional[int] = None
    chunk_hs_codes: List[str] = []
    cur_lines: List[str] = []
    cur_p_start = 1
    cur_p_end = 1
    seq = 0

    def _build_prefix(
        chap_label: str,
        chap_num: Optional[int],
        hs_codes: List[str],
        has_table_rows: bool,
    ) -> Tuple[str, Optional[str], str, str]:
        effective_chap = chap_label
        if hs_codes:
            first_hs = hs_codes[0]
            last_hs = hs_codes[-1]
            hs_chap = int(first_hs.split(".")[0])
            if chap_num != hs_chap:
                effective_chap = f"Chapitre {hs_chap}"
            if len(hs_codes) == 1:
                hs_label = f"Position SH {first_hs}"
                art_id: Optional[str] = f"SH {first_hs}"
                hs_slug = first_hs.replace(".", "_")
            else:
                hs_label = f"Positions SH {first_hs}–{last_hs}"
                art_id = f"SH {first_hs}-{last_hs}"
                hs_slug = f"{first_hs}_{last_hs}".replace(".", "_")
        else:
            hs_label = "Règles générales / Notes"
            art_id = None
            hs_slug = "notes"

        h_path = f"{effective_chap} > {hs_label}"
        header_line = f"[{title} ({year}) | {h_path}]\n"
        if hs_codes or has_table_rows:
            prefix = f"{header_line}{TARIFF_HEADER}\n"
        else:
            prefix = header_line
        return h_path, art_id, hs_slug, prefix

    def emit() -> None:
        nonlocal seq
        if not cur_lines:
            return
        seq += 1
        has_table = any(ln.startswith("|") for ln in cur_lines)
        h_path, art_id, hs_slug, prefix = _build_prefix(
            cur_chapitre, cur_chapitre_num, chunk_hs_codes, has_table
        )
        body = prefix + "\n".join(cur_lines)
        chunks.append(
            LegalChunk(
                chunk_id=f"{doc_id}__sh_{hs_slug}__{seq:04d}",
                doc_id=doc_id,
                domain=domain,
                jurisdiction=jurisdiction,
                document_title=title,
                effective_year=year,
                status=status,
                hierarchy_path=h_path,
                article_id=art_id,
                page_start=cur_p_start,
                page_end=cur_p_end,
                chunk_type="tariff_group",
                token_estimate=estimate_tokens(body),
                text=body,
            )
        )

    for p_num, p_text in pages:
        for line in p_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped == TARIFF_HEADER:
                continue

            chap_m = CHAPITRE_TEC_RE.match(stripped)
            if chap_m:
                new_chap_label = chap_m.group(1).strip()
                new_chap_num = int(chap_m.group(2))
                if cur_lines and new_chap_num != cur_chapitre_num:
                    emit()
                    cur_lines = []
                    chunk_hs_codes = []
                    cur_p_start = p_num
                cur_chapitre = new_chap_label
                cur_chapitre_num = new_chap_num

            hs_code = extract_hs4_heading(stripped)
            cur_last_hs = chunk_hs_codes[-1] if chunk_hs_codes else None
            # Si le code SH change de chapitre (ex. 53.xx -> 54.xx), couper avant d'ajouter
            hs_chap_changed = (
                bool(hs_code and cur_last_hs)
                and hs_code.split(".")[0] != cur_last_hs.split(".")[0]
            )

            # Vérifier le budget exact en incluant le préfixe
            next_hs = (
                chunk_hs_codes + [hs_code]
                if hs_code and hs_code not in chunk_hs_codes
                else chunk_hs_codes
            )
            _, _, _, next_prefix = _build_prefix(
                cur_chapitre,
                cur_chapitre_num,
                next_hs,
                any(ln.startswith("|") for ln in cur_lines) or stripped.startswith("|"),
            )
            cur_body_tok = estimate_tokens("\n".join(cur_lines)) if cur_lines else 0
            projected_tok = estimate_tokens(next_prefix + "\n".join(cur_lines + [stripped]))

            should_split = bool(cur_lines) and (
                hs_chap_changed
                or (hs_code and cur_last_hs and hs_code != cur_last_hs and cur_body_tok > 200)
                or projected_tok > max_tokens
            )
            if should_split:
                emit()
                cur_lines = []
                chunk_hs_codes = []
                cur_p_start = p_num

            # Garantir qu'une ligne isolée très longue ne dépasse pas max_tokens
            single_hs = [hs_code] if hs_code else []
            _, _, _, single_prefix = _build_prefix(
                cur_chapitre,
                cur_chapitre_num,
                chunk_hs_codes or single_hs,
                stripped.startswith("|"),
            )
            line_budget = max(80, max_tokens - estimate_tokens(single_prefix) - 2)
            sub_lines = _split_oversized_unit(stripped, line_budget)

            for sub in sub_lines:
                if cur_lines:
                    _, _, _, cand_prefix = _build_prefix(
                        cur_chapitre,
                        cur_chapitre_num,
                        chunk_hs_codes + ([hs_code] if hs_code and hs_code not in chunk_hs_codes else []),
                        any(ln.startswith("|") for ln in cur_lines) or sub.startswith("|"),
                    )
                    if estimate_tokens(cand_prefix + "\n".join(cur_lines + [sub])) > max_tokens:
                        emit()
                        cur_lines = []
                        chunk_hs_codes = []
                        cur_p_start = p_num
                if hs_code and hs_code not in chunk_hs_codes:
                    chunk_hs_codes.append(hs_code)
                if not cur_lines:
                    cur_p_start = p_num
                cur_lines.append(sub)
                cur_p_end = p_num

    emit()
    return chunks, "tariff_hs_grouping"
