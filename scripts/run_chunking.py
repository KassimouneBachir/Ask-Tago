"""Point d'entrée CLI pour la Phase 2 : Chunking hiérarchique et tabulaire Ask TAGO."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from ask_tago.chunking.pipeline import run_chunking_pipeline  # noqa: E402
from ask_tago.config import load_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 2 Ask TAGO : découpage hiérarchique par article et TEC SH2022."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "pipeline.yaml",
        help="Chemin du fichier YAML de configuration.",
    )
    parser.add_argument(
        "--normalized-dir",
        type=Path,
        default=None,
        help="Dossier des Markdown normalisés (défaut : data/normalized).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Dossier de sortie des JSONL (défaut : data/chunks).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=800,
        help="Budget maximal de tokens par chunk (défaut : 800).",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=100,
        help="Chevauchement en tokens pour les articles longs (défaut : 100).",
    )
    parser.add_argument(
        "--include-tec",
        action="store_true",
        help="Inclut le TEC SH2022 dans les chunks RAG actifs (isolé par défaut).",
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

    norm_dir = args.normalized_dir or (PROJECT_ROOT / config.paths.normalized_dir)
    out_dir = args.output_dir or (PROJECT_ROOT / config.paths.chunks_dir)

    report = run_chunking_pipeline(
        config=config,
        normalized_dir=norm_dir,
        output_dir=out_dir,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
        include_tec=args.include_tec,
    )

    print(
        f"\n[Bilan Phase 2] Documents: {report.total_documents} | "
        f"Chunks totaux: {report.total_chunks} | Moyenne: {report.avg_tokens} tok | "
        f"Max: {report.max_tokens} tok"
    )
    print(f"Répartition par domaine : {report.chunks_by_domain}")
    print(f"Répartition par type    : {report.chunks_by_type}")
    print(f"Export principal        : {out_dir / 'chunks_all.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
