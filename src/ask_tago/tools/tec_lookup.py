"""Outil déterministe SQLite + FTS5 pour le Tarif Extérieur Commun (TEC SH2022)."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel

from ask_tago.retrieval.bm25_index import fold_accents
from ask_tago.retrieval.schemas import RetrievedChunk

PAGE_MARKER_RE = re.compile(r"^<!--\s*PAGE\s+(\d+)\s*-->$")
NTS_CODE_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}$")
HS_QUERY_RE = re.compile(r"\b(\d{2}\.\d{2}|\d{4}\.\d{2}(?:\.\d{2}){0,2}|\d{4,10})\b")
TEC_DOC_ID = "douanes_uemoa__tarif_ext_rieur_commun_tec_sh2022_2022"
TEC_TITLE = "Tarif Extérieur Commun (TEC SH2022)"


class TECTariffRow(BaseModel):
    """Ligne tarifaire structurée extraite du TEC SH2022 (UEMOA/CEDEAO)."""

    nts: str
    hs4: str
    hs6: str
    chapter: int
    designation: str
    us: str = ""
    dd: float = 0.0
    rs: float = 0.0
    pcs: float = 0.0
    pc: float = 0.0
    page_number: int = 1


def _parse_rate(val: str) -> float:
    cleaned = val.strip().replace(",", ".")
    if not cleaned:
        return 0.0
    return float(cleaned)


def _normalize_hs_digits(code: str) -> str:
    return re.sub(r"[^0-9]", "", code)


def build_tec_sqlite_db(tec_md_path: Path, db_path: Path) -> int:
    """Construit la base SQLite + index FTS5 depuis le Markdown normalisé du TEC SH2022."""
    md_text = tec_md_path.read_text(encoding="utf-8")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    rows: List[TECTariffRow] = []
    cur_page = 1
    cur_hs4_desc = ""
    cur_subgroup_desc = ""
    seen_nts: set[str] = set()
    parent_descs: dict[str, str] = {}

    for line in md_text.splitlines():
        pm = PAGE_MARKER_RE.match(line.strip())
        if pm:
            cur_page = int(pm.group(1))
            continue
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 8:
            continue
        pos_cell, nts, desig = cells[0], cells[1], cells[2]
        if pos_cell and not NTS_CODE_RE.match(nts):
            cur_hs4_desc = desig
            cur_subgroup_desc = ""
            continue
        if not pos_cell and not nts and desig:
            cur_subgroup_desc = desig
            continue
        if not NTS_CODE_RE.match(nts):
            continue
        if nts in seen_nts:
            continue
        seen_nts.add(nts)
        parent_descs[nts] = " ".join(p for p in (cur_hs4_desc, cur_subgroup_desc) if p).strip()
        digits = _normalize_hs_digits(nts)
        hs4 = f"{digits[:2]}.{digits[2:4]}"
        hs6 = f"{digits[:4]}.{digits[4:6]}"
        chapter = int(digits[:2])
        rows.append(
            TECTariffRow(
                nts=nts,
                hs4=hs4,
                hs6=hs6,
                chapter=chapter,
                designation=cells[2],
                us=cells[3],
                dd=_parse_rate(cells[4]),
                rs=_parse_rate(cells[5]),
                pcs=_parse_rate(cells[6]),
                pc=_parse_rate(cells[7]),
                page_number=cur_page,
            )
        )

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE tariffs (
                nts TEXT PRIMARY KEY,
                nts_digits TEXT NOT NULL,
                hs4 TEXT NOT NULL,
                hs6 TEXT NOT NULL,
                chapter INTEGER NOT NULL,
                designation TEXT NOT NULL,
                us TEXT NOT NULL,
                dd REAL NOT NULL,
                rs REAL NOT NULL,
                pcs REAL NOT NULL,
                pc REAL NOT NULL,
                page_number INTEGER NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_tariffs_digits ON tariffs(nts_digits)")
        conn.execute("CREATE INDEX idx_tariffs_hs4 ON tariffs(hs4)")
        conn.execute("CREATE INDEX idx_tariffs_chapter ON tariffs(chapter)")
        conn.execute(
            """
            CREATE VIRTUAL TABLE tariffs_fts USING fts5(
                nts,
                hs4,
                designation,
                tokenize='unicode61 remove_diacritics 2'
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO tariffs (
                nts, nts_digits, hs4, hs6, chapter, designation,
                us, dd, rs, pcs, pc, page_number
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.nts,
                    _normalize_hs_digits(r.nts),
                    r.hs4,
                    r.hs6,
                    r.chapter,
                    r.designation,
                    r.us,
                    r.dd,
                    r.rs,
                    r.pcs,
                    r.pc,
                    r.page_number,
                )
                for r in rows
            ],
        )
        conn.executemany(
            "INSERT INTO tariffs_fts (nts, hs4, designation) VALUES (?, ?, ?)",
            [
                (r.nts, r.hs4, f"{parent_descs.get(r.nts, '')} {r.designation}".strip())
                for r in rows
            ],
        )
        conn.commit()
    finally:
        conn.close()

    return len(rows)


class TECTariffTool:
    """Client léger et déterministe de recherche tarifaire TEC SH2022 (< 5 ms)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    @property
    def is_available(self) -> bool:
        return self.db_path.exists()

    def _row_from_tuple(self, tup: tuple) -> TECTariffRow:
        return TECTariffRow(
            nts=tup[0],
            hs4=tup[1],
            hs6=tup[2],
            chapter=tup[3],
            designation=tup[4],
            us=tup[5],
            dd=tup[6],
            rs=tup[7],
            pcs=tup[8],
            pc=tup[9],
            page_number=tup[10],
        )

    def lookup_by_code(self, code: str, limit: int = 10) -> List[TECTariffRow]:
        """Recherche exacte (10 chiffres) ou par préfixe (4, 6 ou 8 chiffres) dans SQLite."""
        if not self.is_available:
            return []
        digits = _normalize_hs_digits(code)
        if len(digits) < 4:
            return []
        conn = sqlite3.connect(str(self.db_path))
        try:
            cur = conn.execute(
                """
                SELECT nts, hs4, hs6, chapter, designation, us, dd, rs, pcs, pc, page_number
                FROM tariffs
                WHERE nts_digits = ? OR nts_digits LIKE ?
                ORDER BY CASE WHEN nts_digits = ? THEN 0 ELSE 1 END, nts
                LIMIT ?
                """,
                (digits, f"{digits}%", digits, limit),
            )
            return [self._row_from_tuple(r) for r in cur.fetchall()]
        finally:
            conn.close()

    def search_by_keyword(self, query: str, limit: int = 8) -> List[TECTariffRow]:
        """Recherche plein texte FTS5 sur les désignations de marchandises."""
        if not self.is_available:
            return []
        tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]+", fold_accents(query).lower())
            if len(tok) >= 3
        ]
        if not tokens:
            return []
        fts_expr = " AND ".join(f'"{tok}"*' for tok in tokens[:5])
        conn = sqlite3.connect(str(self.db_path))
        try:
            cur = conn.execute(
                """
                SELECT t.nts, t.hs4, t.hs6, t.chapter, t.designation,
                       t.us, t.dd, t.rs, t.pcs, t.pc, t.page_number
                FROM tariffs_fts f
                JOIN tariffs t ON t.nts = f.nts
                WHERE tariffs_fts MATCH ?
                ORDER BY bm25(tariffs_fts)
                LIMIT ?
                """,
                (fts_expr, limit),
            )
            return [self._row_from_tuple(r) for r in cur.fetchall()]
        finally:
            conn.close()

    def format_as_chunk(self, rows: List[TECTariffRow], query_label: str = "") -> Optional[RetrievedChunk]:
        """Sérialise des lignes tarifaires exactes sous forme de RetrievedChunk citable."""
        if not rows:
            return None
        first = rows[0]
        p_min = min(r.page_number for r in rows)
        p_max = max(r.page_number for r in rows)
        lines = [
            f"[{TEC_TITLE} (2022) | Outil SQLite TEC | Chapitre {first.chapter:02d} > Position SH {first.hs4}]",
            "| N.T.S. | Désignation des marchandises | US | DD (%) | RS (%) | PCS (%) | PC (%) |",
        ]
        for r in rows:
            lines.append(
                f"| {r.nts} | {r.designation} | {r.us} | "
                f"{r.dd:g} | {r.rs:g} | {r.pcs:g} | {r.pc:g} |"
            )
        suffix = _normalize_hs_digits(query_label or first.nts)[:10]
        return RetrievedChunk(
            chunk_id=f"{TEC_DOC_ID}__tool_nts_{suffix}",
            doc_id=TEC_DOC_ID,
            domain="douanes_uemoa",
            jurisdiction="UEMOA",
            document_title=TEC_TITLE,
            effective_year=2022,
            hierarchy_path=f"Chapitre {first.chapter:02d} > Position SH {first.hs4} ({first.nts})",
            article_id=f"SH {first.nts}",
            page_start=p_min,
            page_end=p_max,
            chunk_type="tariff_tool",
            text="\n".join(lines),
            bm25_rank=None,
            dense_rank=None,
            rrf_score=1.0,
            rerank_score=1.0,
            final_score=1.0,
        )
