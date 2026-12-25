"""Outils déterministes neuro-symboliques (Phase 4 — Ask TAGO : TEC SH2022 & Calculs)."""

from ask_tago.tools.symbolic_calc import (
    CalculationResult,
    compute_corporate_tax,
    compute_customs_duties,
    compute_vat,
    detect_and_compute,
)
from ask_tago.tools.tec_lookup import TECTariffRow, TECTariffTool, build_tec_sqlite_db

__all__ = [
    "CalculationResult",
    "TECTariffRow",
    "TECTariffTool",
    "build_tec_sqlite_db",
    "compute_corporate_tax",
    "compute_customs_duties",
    "compute_vat",
    "detect_and_compute",
]
