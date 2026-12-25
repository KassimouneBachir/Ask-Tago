"""Découpage hiérarchique atomique par Article avec repli borné (800 tokens / 100 overlap)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from ask_tago.chunking.schemas import LegalChunk

PAGE_MARKER_RE = re.compile(r"^<!--\s*PAGE\s+(\d+)\s*-->$")

# Hiérarchie statutaire francophone (OHADA, CGI Niger, Code des Douanes, UEMOA)
_ORDINAL = r"(?:PREMIER|PREMIERE|PREMIÈRE|UNIQUE|PRELIMINAIRE|PRÉLIMINAIRE|[IVXLCDM\d]+)"
LIVRE_RE = re.compile(rf"^\s*(LIVRE\s+{_ORDINAL}[^\n]{{0,120}})$", re.IGNORECASE)
TITRE_RE = re.compile(rf"^\s*(TITRE\s+{_ORDINAL}[^\n]{{0,120}})$", re.IGNORECASE)
CHAPITRE_RE = re.compile(rf"^\s*(CHAPITRE\s+{_ORDINAL}[^\n]{{0,120}})$", re.IGNORECASE)
SECTION_RE = re.compile(rf"^\s*(SECTION\s+{_ORDINAL}[^\n]{{0,120}})$", re.IGNORECASE)

# Début d'article : "Article premier :", "Article 1er.", "Article 45 bis :", "Art. 112 -",
# "Article vingt-trois :", "ARTICLE QUARANTE DEUX :", ou avec artefact de marge OCR ("« Article 5", "| Article 10")
_FR_NUM_ATOM = (
    r"(?:premier|première|premiere|unique|"
    r"un|une|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|"
    r"onze|douze|treize|quatorze|quinze|seize|"
    r"vingt|trente|quarante|cinquante|soixante)"
)
_FR_SPELLED_NUM = (
    rf"{_FR_NUM_ATOM}(?:(?:\s*-\s*|\s+)(?:et(?:\s*-\s*|\s+))?{_FR_NUM_ATOM}){{0,3}}"
)
_LATIN_SUFFIX = (
    r"(?:bis|ter|quater|quinquies|sexies|septies|octies|nonies|"
    r"decies|undecies|duodecies|terdecies|quaterdecies|"
    r"quinquiesdecies|sexiesdecies|septiesdecies|octiesdecies|noniesdecies)"
)
_NUMERIC_ART = (
    rf"\d+(?:-\d+)?(?:er|ère|ere)?"
    rf"(?:[-\s]*{_LATIN_SUFFIX}|\s+[A-Z](?=\s*[:.\-–—]|\s*$))?"
)
_OCR_MARGIN_PREFIX = r"""^\s*[«»“”"'|.:•\-–—\s]{0,6}"""
ARTICLE_START_RE = re.compile(
    rf"{_OCR_MARGIN_PREFIX}(?:Article|Art\.?)\s+"
    rf"(?:"
    rf"(?P<num>{_NUMERIC_ART})(?:\s*[:.\-–—]|\s|$)"
    rf"|(?P<ord>premier|première|premiere|unique)(?:\s*[:.\-–—]|\s|$)"
    rf"|(?P<word>{_FR_SPELLED_NUM})(?:\s*[:.\-–—]|\s*$)"
    rf")",
    re.IGNORECASE,
)


def _extract_article_id(match: re.Match[str]) -> str:
    raw = match.group("num") or match.group("ord") or match.group("word") or ""
    return re.sub(r"\s+", " ", raw).strip()


def estimate_tokens(text: str) -> int:
    """Estimation rapide et déterministe du nombre de tokens (environ 1 token ≈ 4 car. en français)."""
    return max(1, len(text) // 4)


def parse_frontmatter_and_pages(md_text: str) -> Tuple[Dict[str, str], List[Tuple[int, str]]]:
    """Extrait le frontmatter YAML simple et la liste (page_num, texte)."""
    meta: Dict[str, str] = {}
    body = md_text
    if md_text.startswith("---\n"):
        end_idx = md_text.find("\n---\n", 4)
        if end_idx != -1:
            fm_block = md_text[4:end_idx]
            body = md_text[end_idx + 5 :]
            for line in fm_block.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip().strip('"')

    pages: List[Tuple[int, str]] = []
    cur_page = 1
    buf: List[str] = []
    for line in body.splitlines():
        m = PAGE_MARKER_RE.match(line.strip())
        if m:
            if buf:
                pages.append((cur_page, "\n".join(buf).strip()))
                buf = []
            cur_page = int(m.group(1))
        else:
            buf.append(line)
    if buf:
        pages.append((cur_page, "\n".join(buf).strip()))
    return meta, pages


def _pack_units(units: List[str], sep: str, max_tokens: int) -> List[str]:
    """Regroupe des unités de texte dans la limite stricte de max_tokens."""
    packed: List[str] = []
    cur: List[str] = []
    for unit in units:
        candidate = sep.join(cur + [unit]) if cur else unit
        if cur and estimate_tokens(candidate) > max_tokens:
            packed.append(sep.join(cur))
            cur = [unit]
        else:
            cur.append(unit)
    if cur:
        packed.append(sep.join(cur))
    return packed


def _split_oversized_unit(unit: str, max_tokens: int) -> List[str]:
    """Garantit qu'aucune unité élémentaire ne dépasse max_tokens (lignes -> phrases -> mots)."""
    if estimate_tokens(unit) <= max_tokens:
        return [unit]

    # 1. Découpage par lignes simples
    lines = [ln.strip() for ln in unit.splitlines() if ln.strip()]
    if len(lines) > 1:
        sub_units: List[str] = []
        for ln in lines:
            sub_units.extend(_split_oversized_unit(ln, max_tokens))
        return _pack_units(sub_units, "\n", max_tokens)

    # 2. Découpage par phrases / clauses
    sentences = [s.strip() for s in re.split(r"(?<=[.;:])\s+", unit) if s.strip()]
    if len(sentences) > 1:
        sub_units = []
        for sent in sentences:
            sub_units.extend(_split_oversized_unit(sent, max_tokens))
        return _pack_units(sub_units, " ", max_tokens)

    # 3. Découpage par mots (ou tranche de caractères en dernier recours)
    words = unit.split()
    if len(words) > 1:
        max_chars = max(4, max_tokens * 4)
        safe_words: List[str] = []
        for w in words:
            if estimate_tokens(w) > max_tokens:
                for i in range(0, len(w), max_chars):
                    safe_words.append(w[i : i + max_chars])
            else:
                safe_words.append(w)
        return _pack_units(safe_words, " ", max_tokens)

    max_chars = max(4, max_tokens * 4)
    return [unit[i : i + max_chars] for i in range(0, len(unit), max_chars)]


def _split_long_block(text: str, max_tokens: int, overlap_tokens: int) -> List[str]:
    """Découpe un bloc long aux frontières de paragraphes/lignes/phrases avec borne stricte."""
    if estimate_tokens(text) <= max_tokens:
        return [text]

    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: List[str] = []
    for para in raw_paragraphs:
        units.extend(_split_oversized_unit(para, max_tokens))

    parts: List[str] = []
    cur_units: List[str] = []

    for unit in units:
        candidate = "\n\n".join(cur_units + [unit]) if cur_units else unit
        if cur_units and estimate_tokens(candidate) > max_tokens:
            parts.append("\n\n".join(cur_units))
            overlap_units: List[str] = []
            for prev in reversed(cur_units):
                ov_candidate = "\n\n".join([prev] + overlap_units)
                full_candidate = "\n\n".join([prev] + overlap_units + [unit])
                if (
                    estimate_tokens(ov_candidate) <= overlap_tokens
                    and estimate_tokens(full_candidate) <= max_tokens
                ):
                    overlap_units.insert(0, prev)
                else:
                    break
            cur_units = overlap_units + [unit]
        else:
            cur_units.append(unit)

    if cur_units:
        parts.append("\n\n".join(cur_units))
    return parts


def _format_breadcrumb(
    title: str,
    year: Optional[int],
    hierarchy: Dict[str, str],
    article_id: Optional[str],
) -> Tuple[str, str]:
    crumbs = [hierarchy[k] for k in ("livre", "titre", "chapitre", "section") if hierarchy.get(k)]
    if article_id:
        crumbs.append(f"Article {article_id}")
    hierarchy_path = " > ".join(crumbs) if crumbs else "Corps du texte"
    year_str = f" ({year})" if year else ""
    header = f"[{title}{year_str} | {hierarchy_path}]"
    return hierarchy_path, header


def split_legal_markdown(
    md_text: str,
    max_tokens: int = 800,
    overlap_tokens: int = 100,
) -> Tuple[List[LegalChunk], str]:
    """Découpe un document Markdown normalisé en chunks hiérarchiques par article ou section."""
    meta, pages = parse_frontmatter_and_pages(md_text)
    doc_id = meta.get("doc_id", "unknown_doc")
    domain = meta.get("domain", "unknown")
    jurisdiction = meta.get("jurisdiction", "Niger")
    title = meta.get("title", doc_id)
    raw_year = meta.get("effective_year", "null")
    year = int(raw_year) if raw_year.isdigit() else None
    status = meta.get("status", "active")

    annotated_lines: List[Tuple[int, str]] = []
    for p_num, p_text in pages:
        for line in p_text.splitlines():
            annotated_lines.append((p_num, line))

    article_hits = sum(1 for _, ln in annotated_lines if ARTICLE_START_RE.match(ln))
    if article_hits < 3 or (len(pages) >= 20 and article_hits / len(pages) < 0.25):
        return _split_non_codified_document(
            meta=meta,
            year=year,
            pages=pages,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        ), "section_fallback"

    hierarchy: Dict[str, str] = {}
    chunks: List[LegalChunk] = []
    cur_article_id: Optional[str] = None
    cur_lines: List[str] = []
    cur_page_start = 1
    cur_page_end = 1
    cur_hierarchy_snapshot: Dict[str, str] = {}
    seq_idx = 0

    def flush_article() -> None:
        nonlocal seq_idx
        if not cur_lines:
            return
        body = "\n".join(cur_lines).strip()
        if len(body) < 25:
            return
        hierarchy_path, header = _format_breadcrumb(
            title, year, cur_hierarchy_snapshot, cur_article_id
        )
        body_budget = max(80, max_tokens - estimate_tokens(header + "\n") - 2)
        sub_blocks = _split_long_block(
            body,
            max_tokens=body_budget,
            overlap_tokens=min(overlap_tokens, body_budget // 3),
        )
        art_slug = re.sub(r"[^a-z0-9]+", "_", (cur_article_id or "preambule").lower()).strip("_")
        for sub in sub_blocks:
            seq_idx += 1
            full_text = f"{header}\n{sub}"
            c_type = "article" if len(sub_blocks) == 1 else "article_part"
            if cur_article_id is None:
                c_type = "section"
            chunks.append(
                LegalChunk(
                    chunk_id=f"{doc_id}__art_{art_slug}__{seq_idx:04d}",
                    doc_id=doc_id,
                    domain=domain,
                    jurisdiction=jurisdiction,
                    document_title=title,
                    effective_year=year,
                    status=status,
                    hierarchy_path=hierarchy_path,
                    article_id=cur_article_id,
                    page_start=cur_page_start,
                    page_end=cur_page_end,
                    chunk_type=c_type,
                    token_estimate=estimate_tokens(full_text),
                    text=full_text,
                )
            )

    for p_num, line in annotated_lines:
        stripped = line.strip()
        if not stripped:
            if cur_lines:
                cur_lines.append("")
            continue

        if LIVRE_RE.match(stripped):
            flush_article()
            cur_lines, cur_article_id = [], None
            hierarchy = {"livre": stripped[:100]}
            continue
        if TITRE_RE.match(stripped):
            flush_article()
            cur_lines, cur_article_id = [], None
            hierarchy["titre"] = stripped[:100]
            hierarchy.pop("chapitre", None)
            hierarchy.pop("section", None)
            continue
        if CHAPITRE_RE.match(stripped):
            flush_article()
            cur_lines, cur_article_id = [], None
            hierarchy["chapitre"] = stripped[:100]
            hierarchy.pop("section", None)
            continue
        if SECTION_RE.match(stripped):
            flush_article()
            cur_lines, cur_article_id = [], None
            hierarchy["section"] = stripped[:100]
            continue

        art_match = ARTICLE_START_RE.match(stripped)
        if art_match:
            flush_article()
            cur_article_id = _extract_article_id(art_match)
            cur_lines = [stripped]
            cur_page_start = p_num
            cur_page_end = p_num
            cur_hierarchy_snapshot = dict(hierarchy)
        else:
            if not cur_lines:
                cur_page_start = p_num
                cur_hierarchy_snapshot = dict(hierarchy)
            cur_lines.append(stripped)
            cur_page_end = p_num

    flush_article()
    return chunks, "article_hierarchical"


def _split_non_codified_document(
    meta: Dict[str, str],
    year: Optional[int],
    pages: List[Tuple[int, str]],
    max_tokens: int,
    overlap_tokens: int,
) -> List[LegalChunk]:
    """Repli propre pour les guides, chartes et fiches pratiques sans articles numérotés."""
    doc_id = meta.get("doc_id", "unknown_doc")
    domain = meta.get("domain", "unknown")
    jurisdiction = meta.get("jurisdiction", "Niger")
    title = meta.get("title", doc_id)
    status = meta.get("status", "active")

    year_str = f" ({year})" if year else ""
    sample_header = f"[{title}{year_str} | Section 9999 (p. 999-999)]\n"
    body_budget = max(80, max_tokens - estimate_tokens(sample_header) - 2)
    eff_overlap = min(overlap_tokens, body_budget // 3)

    chunks: List[LegalChunk] = []
    full_blocks: List[Tuple[int, str]] = []
    for p_num, p_text in pages:
        for para in re.split(r"\n\s*\n", p_text):
            cleaned = para.strip()
            if not cleaned:
                continue
            for sub in _split_oversized_unit(cleaned, body_budget):
                full_blocks.append((p_num, sub))

    cur_texts: List[str] = []
    cur_p_start = full_blocks[0][0] if full_blocks else 1
    cur_p_end = cur_p_start
    idx = 0

    def emit() -> None:
        nonlocal idx
        if not cur_texts:
            return
        idx += 1
        h_path = f"Section {idx} (p. {cur_p_start}-{cur_p_end})"
        body = f"[{title}{year_str} | {h_path}]\n" + "\n\n".join(cur_texts)
        chunks.append(
            LegalChunk(
                chunk_id=f"{doc_id}__sec_{idx:04d}",
                doc_id=doc_id,
                domain=domain,
                jurisdiction=jurisdiction,
                document_title=title,
                effective_year=year,
                status=status,
                hierarchy_path=h_path,
                article_id=None,
                page_start=cur_p_start,
                page_end=cur_p_end,
                chunk_type="section",
                token_estimate=estimate_tokens(body),
                text=body,
            )
        )

    for p_num, para in full_blocks:
        candidate = "\n\n".join(cur_texts + [para]) if cur_texts else para
        if cur_texts and estimate_tokens(candidate) > body_budget:
            emit()
            ov: List[str] = []
            for prev in reversed(cur_texts):
                ov_candidate = "\n\n".join([prev] + ov)
                full_candidate = "\n\n".join([prev] + ov + [para])
                if (
                    estimate_tokens(ov_candidate) <= eff_overlap
                    and estimate_tokens(full_candidate) <= body_budget
                ):
                    ov.insert(0, prev)
                else:
                    break
            cur_texts = ov + [para]
            cur_p_start = p_num
            cur_p_end = p_num
        else:
            if not cur_texts:
                cur_p_start = p_num
            cur_texts.append(para)
            cur_p_end = p_num

    emit()
    return chunks
