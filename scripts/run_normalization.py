"""Point d'entrée CLI pour la Phase 1 : Normalisation et nettoyage du corpus Ask TAGO."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Permet l'exécution directe sans installation editable préalable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from ask_tago.config import load_config  # noqa: E402
from ask_tago.ingestion.pipeline import run_normalization_pipeline  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 1 Ask TAGO : normalisation multi-formats vers Markdown UTF-8."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "pipeline.yaml",
        help="Chemin du fichier YAML de configuration.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Surcharge du dossier source (ex. data/raw).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Surcharge du dossier de sortie (ex. data/normalized).",
    )
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        help="Ignore temporairement les PDF nécessitant OCR (mode test rapide).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Limite le nombre de pages extraites par PDF (utile en débogage).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limite le nombre total de fichiers traités.",
    )
    return parser


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args()
    config = load_config(args.config)

    raw_dir = args.raw_dir or (PROJECT_ROOT / config.paths.raw_dir)
    out_dir = args.output_dir or (PROJECT_ROOT / config.paths.normalized_dir)

    report = run_normalization_pipeline(
        config=config,
        raw_dir=raw_dir,
        output_dir=out_dir,
        skip_ocr=args.skip_ocr,
        max_pages=args.max_pages,
        limit=args.limit,
    )

    print(
        f"\n[Bilan Phase 1] Découverts: {report.total_discovered} | "
        f"Réussis: {report.succeeded} | Ignorés: {report.skipped} | Échecs: {report.failed}"
    )
    print(f"Manifest d'audit écrit dans : {out_dir / 'manifest.json'}")
    return 0 if report.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
