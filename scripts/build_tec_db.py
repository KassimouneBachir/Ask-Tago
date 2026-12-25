"""Construit la base SQLite + FTS5 dédiée au TEC SH2022 (outil déterministe Voie A)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ask_tago.config import load_config  # noqa: E402
from ask_tago.tools.tec_lookup import build_tec_sqlite_db  # noqa: E402


def main() -> int:
    cfg = load_config(PROJECT_ROOT / "configs" / "pipeline.yaml")
    tec_md = (
        PROJECT_ROOT
        / cfg.paths.normalized_dir
        / "douanes_uemoa"
        / "douanes_uemoa__tarif_ext_rieur_commun_tec_sh2022_2022.md"
    )
    db_path = PROJECT_ROOT / cfg.paths.tec_db_path
    if not tec_md.exists():
        print(f"Erreur : fichier TEC normalisé introuvable ({tec_md})")
        return 1

    t0 = time.perf_counter()
    count = build_tec_sqlite_db(tec_md, db_path)
    elapsed = time.perf_counter() - t0
    size_kb = db_path.stat().st_size / 1024.0
    print(f"[Outil TEC SQLite] {count} sous-positions N.T.S. indexées en {elapsed:.2f}s -> {db_path} ({size_kb:.1f} Ko)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
