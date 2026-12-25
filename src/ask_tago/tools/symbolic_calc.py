"""Moteur de calcul symbolique déterministe (TVA, ISB/IMF, droits de douane DD/RS/PCS/PC)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from ask_tago.retrieval.bm25_index import fold_accents
from ask_tago.tools.tec_lookup import TECTariffRow

AMOUNT_FCFA_RE = re.compile(
    r"(\d{1,3}(?:[\s\u00a0.]\d{3})+|\d+(?:[.,]\d+)?)\s*"
    r"(millions?|milliards?|mille)?\s*(?:de\s+)?(?:f\s*cfa|fcfa|xof)",
    re.IGNORECASE,
)


class CalculationResult(BaseModel):
    """Résultat arithmétique exact produit par le nœud Symbolic_Calc."""

    calc_type: str
    currency: str = "FCFA"
    inputs: Dict[str, float] = Field(default_factory=dict)
    breakdown: Dict[str, float] = Field(default_factory=dict)
    summary: str


def compute_vat(amount_ht: float, vat_pct: float = 19.0) -> CalculationResult:
    """Calcule la TVA (taux normal Niger = 19 %) et le montant TTC."""
    tva = round(amount_ht * (vat_pct / 100.0), 2)
    ttc = round(amount_ht + tva, 2)
    return CalculationResult(
        calc_type="tva",
        inputs={"amount_ht": amount_ht, "vat_pct": vat_pct},
        breakdown={"tva": tva, "total_ttc": ttc},
        summary=(
            f"Calcul TVA exact : Base HT = {amount_ht:,.0f} FCFA | "
            f"TVA ({vat_pct:g} %) = {tva:,.0f} FCFA | TTC = {ttc:,.0f} FCFA"
        ).replace(",", " "),
    )


def compute_corporate_tax(
    taxable_profit: float,
    revenue: float = 0.0,
    is_rate_pct: float = 30.0,
    imf_rate_pct: float = 1.0,
) -> CalculationResult:
    """Calcule l'impôt sur les sociétés (IS) vs l'impôt minimum forfaitaire (IMF)."""
    is_due = round(max(0.0, taxable_profit) * (is_rate_pct / 100.0), 2)
    imf_due = round(max(0.0, revenue) * (imf_rate_pct / 100.0), 2)
    payable = max(is_due, imf_due)
    return CalculationResult(
        calc_type="is_imf",
        inputs={
            "taxable_profit": taxable_profit,
            "revenue": revenue,
            "is_rate_pct": is_rate_pct,
            "imf_rate_pct": imf_rate_pct,
        },
        breakdown={"is": is_due, "imf": imf_due, "payable": payable},
        summary=(
            f"Calcul IS/IMF exact : IS ({is_rate_pct:g} %) = {is_due:,.0f} FCFA | "
            f"IMF ({imf_rate_pct:g} %) = {imf_due:,.0f} FCFA | Impôt dû = {payable:,.0f} FCFA"
        ).replace(",", " "),
    )


def compute_customs_duties(
    caf_value: float,
    dd_pct: float,
    rs_pct: float = 1.0,
    pcs_pct: float = 0.8,
    pc_pct: float = 0.5,
    vat_pct: float = 19.0,
) -> CalculationResult:
    """Calcule les droits et taxes douaniers UEMOA/Niger sur la valeur CAF."""
    dd = round(caf_value * (dd_pct / 100.0), 2)
    rs = round(caf_value * (rs_pct / 100.0), 2)
    pcs = round(caf_value * (pcs_pct / 100.0), 2)
    pc = round(caf_value * (pc_pct / 100.0), 2)
    border_taxes = round(dd + rs + pcs + pc, 2)
    vat_base = round(caf_value + border_taxes, 2)
    tva = round(vat_base * (vat_pct / 100.0), 2)
    total_duties = round(border_taxes + tva, 2)
    landed_cost = round(caf_value + total_duties, 2)
    return CalculationResult(
        calc_type="customs_duties",
        inputs={
            "caf_value": caf_value,
            "dd_pct": dd_pct,
            "rs_pct": rs_pct,
            "pcs_pct": pcs_pct,
            "pc_pct": pc_pct,
            "vat_pct": vat_pct,
        },
        breakdown={
            "dd": dd,
            "rs": rs,
            "pcs": pcs,
            "pc": pc,
            "border_taxes": border_taxes,
            "vat_base": vat_base,
            "tva": tva,
            "total_duties": total_duties,
            "landed_cost": landed_cost,
        },
        summary=(
            f"Calcul douanier exact (valeur CAF = {caf_value:,.0f} FCFA) : "
            f"DD ({dd_pct:g} %) = {dd:,.0f} | RS ({rs_pct:g} %) = {rs:,.0f} | "
            f"PCS ({pcs_pct:g} %) = {pcs:,.0f} | PC ({pc_pct:g} %) = {pc:,.0f} | "
            f"TVA ({vat_pct:g} % sur {vat_base:,.0f}) = {tva:,.0f} | "
            f"Total droits & taxes = {total_duties:,.0f} FCFA | Coût rendu = {landed_cost:,.0f} FCFA"
        ).replace(",", " "),
    )


def _extract_fcfa_amount(question: str) -> Optional[float]:
    m = AMOUNT_FCFA_RE.search(question)
    if not m:
        return None
    raw_num = m.group(1).replace(" ", "").replace("\u00a0", "")
    # Si un point sert de séparateur de milliers ("10.000.000"), le supprimer
    if re.match(r"^\d{1,3}(?:\.\d{3})+$", raw_num):
        raw_num = raw_num.replace(".", "")
    else:
        raw_num = raw_num.replace(",", ".")
    val = float(raw_num)
    mult = (m.group(2) or "").lower()
    if mult.startswith("milliard"):
        val *= 1_000_000_000
    elif mult.startswith("million"):
        val *= 1_000_000
    elif mult.startswith("mille"):
        val *= 1_000
    return val


def detect_and_compute(
    question: str,
    tec_rows: Optional[List[TECTariffRow]] = None,
) -> Optional[CalculationResult]:
    """Déclenche automatiquement un calcul déterministe si montant FCFA + intention fiscale/douanière."""
    q_norm = fold_accents(question).lower()
    if not any(w in q_norm for w in ("calcul", "combien", "montant", "total", "payer", "droits")):
        return None
    amount = _extract_fcfa_amount(question)
    if amount is None or amount <= 0:
        return None

    if tec_rows and any(w in q_norm for w in ("douane", "dd", "import", "caf", "tec")):
        row = tec_rows[0]
        return compute_customs_duties(
            caf_value=amount,
            dd_pct=row.dd,
            rs_pct=row.rs,
            pcs_pct=row.pcs,
            pc_pct=row.pc,
        )

    if "tva" in q_norm and any(w in q_norm for w in ("ht", "ttc", "calcul", "montant")):
        return compute_vat(amount_ht=amount, vat_pct=19.0)

    if any(w in q_norm for w in ("isb", "impot sur les benefices", "impot sur les societes")):
        return compute_corporate_tax(taxable_profit=amount, revenue=0.0, is_rate_pct=30.0)

    return None
