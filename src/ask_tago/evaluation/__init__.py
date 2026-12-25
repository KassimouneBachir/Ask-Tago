"""Module d'évaluation, comparaison SOTA et étude d'ablation (Phase 4 — Ask TAGO)."""

from ask_tago.evaluation.metrics import (
    AblationSummary,
    EvalCase,
    evaluate_retrieval_mode,
    render_ieee_latex_table,
)
from ask_tago.evaluation.sota import (
    PairedStatTest,
    SOTASystemSummary,
    build_fixed_window_chunks,
    compute_paired_stats,
    render_ieee_sota_table,
)

__all__ = [
    "AblationSummary",
    "EvalCase",
    "PairedStatTest",
    "SOTASystemSummary",
    "build_fixed_window_chunks",
    "compute_paired_stats",
    "evaluate_retrieval_mode",
    "render_ieee_latex_table",
    "render_ieee_sota_table",
]
