"""Utilitaires SOTA (chunking fenêtre fixe, tests statistiques appariés, table LaTeX IEEE)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from ask_tago.chunking.legal_splitter import parse_frontmatter_and_pages
from ask_tago.chunking.schemas import LegalChunk
from ask_tago.evaluation.metrics import AblationSummary


class PairedStatTest(BaseModel):
    """Résultat d'un test statistique apparié entre deux systèmes sur les mêmes requêtes."""

    baseline_name: str
    system_name: str
    n_pairs: int
    mcnemar_b: int  # Baseline correct, Ask TAGO incorrect
    mcnemar_c: int  # Baseline incorrect, Ask TAGO correct
    mcnemar_p_value: float
    wilcoxon_statistic: Optional[float] = None
    wilcoxon_p_value: float
    significant_at_005: bool


class SOTASystemSummary(BaseModel):
    """Synthèse complète d'une configuration comparée (IR + fiabilité agentique)."""

    mode_name: str
    citation: str = ""
    ir_summary: AblationSummary
    oos_count: int = 0
    oos_abstention_rate: Optional[float] = None
    citation_precision_avg: Optional[float] = None
    avg_retries: Optional[float] = None
    notes: List[str] = Field(default_factory=list)


def build_fixed_window_chunks(
    normalized_dir: Path,
    window_tokens: int = 512,
    overlap_tokens: int = 64,
    include_tec: bool = False,
) -> List[LegalChunk]:
    """Construit un corpus découpé à fenêtre fixe (baseline Topić et al., 2026)."""
    char_window = max(64, window_tokens * 4)
    char_overlap = max(0, min(overlap_tokens * 4, char_window // 2))
    step = max(32, char_window - char_overlap)

    chunks: List[LegalChunk] = []
    for md_path in sorted(normalized_dir.rglob("*.md"), key=lambda p: p.as_posix()):
        is_tec = "tec_sh2022" in md_path.stem.lower() or "tarif_ext" in md_path.stem.lower()
        if is_tec and not include_tec:
            continue
        meta, pages = parse_frontmatter_and_pages(md_path.read_text(encoding="utf-8"))
        doc_id = meta.get("doc_id", md_path.stem)
        domain = meta.get("domain", "unknown")
        jurisdiction = meta.get("jurisdiction", "Niger")
        title = meta.get("title", doc_id)
        raw_year = meta.get("effective_year", "null")
        year = int(raw_year) if raw_year.isdigit() else None

        full_text = "\n\n".join(p_txt for _, p_txt in pages if p_txt.strip())
        if not full_text:
            continue

        seq = 0
        for start in range(0, len(full_text), step):
            snippet = full_text[start : start + char_window].strip()
            if len(snippet) < 40:
                continue
            seq += 1
            chunks.append(
                LegalChunk(
                    chunk_id=f"{doc_id}__fw_{window_tokens}__{seq:04d}",
                    doc_id=doc_id,
                    domain=domain,
                    jurisdiction=jurisdiction,
                    document_title=title,
                    effective_year=year,
                    status=meta.get("status", "active"),
                    hierarchy_path=f"FixedWindow {seq} ({window_tokens}/{overlap_tokens})",
                    article_id=None,
                    page_start=1,
                    page_end=max(1, len(pages)),
                    chunk_type="fixed_window",
                    token_estimate=max(1, len(snippet) // 4),
                    text=snippet,
                )
            )
            if start + char_window >= len(full_text):
                break
    return chunks


def compute_paired_stats(
    baseline: AblationSummary,
    system: AblationSummary,
) -> PairedStatTest:
    """Tests appariés McNemar exact (Hit@1) et Wilcoxon signed-rank (MRR@5)."""
    from scipy.stats import binomtest, wilcoxon

    b_map = {c.case_id: c for c in baseline.per_case}
    s_map = {c.case_id: c for c in system.per_case}
    common_ids = sorted(set(b_map) & set(s_map))

    # McNemar exact sur Hit@1 (b = baseline seul gagne, c = Ask TAGO seul gagne)
    b_wins = 0
    c_wins = 0
    diffs_mrr: List[float] = []
    for cid in common_ids:
        bh = int(round(b_map[cid].hit_at_1))
        sh = int(round(s_map[cid].hit_at_1))
        if bh == 1 and sh == 0:
            b_wins += 1
        elif bh == 0 and sh == 1:
            c_wins += 1
        diffs_mrr.append(s_map[cid].mrr_at_5 - b_map[cid].mrr_at_5)

    n_disc = b_wins + c_wins
    if n_disc == 0:
        mcnemar_p = 1.0
    else:
        mcnemar_p = float(binomtest(min(b_wins, c_wins), n=n_disc, p=0.5).pvalue)

    if all(abs(d) < 1e-12 for d in diffs_mrr):
        w_stat: Optional[float] = 0.0
        w_p = 1.0
    else:
        res = wilcoxon(diffs_mrr, zero_method="wilcox")
        w_stat = round(float(res.statistic), 4)
        w_p = float(res.pvalue)

    return PairedStatTest(
        baseline_name=baseline.mode_name,
        system_name=system.mode_name,
        n_pairs=len(common_ids),
        mcnemar_b=b_wins,
        mcnemar_c=c_wins,
        mcnemar_p_value=float(f"{mcnemar_p:.6g}"),
        wilcoxon_statistic=w_stat,
        wilcoxon_p_value=float(f"{w_p:.6g}"),
        significant_at_005=(mcnemar_p < 0.05) or (w_p < 0.05),
    )


def _format_p_latex(p: float) -> str:
    """Formate une p-value en notation IEEE (scientifique si p < 0.001)."""
    if p < 0.001:
        exp = int(f"{p:.2e}".split("e")[1])
        mant = p / (10 ** exp)
        return rf"{mant:.2f}\times 10^{{{exp}}}"
    return f"{p:.4f}"


def render_ieee_sota_table(
    systems: List[SOTASystemSummary],
    stat_tests: Optional[List[PairedStatTest]] = None,
) -> str:
    """Génère un tableau LaTeX IEEE comparatif (IR + fiabilité agentique + p-values)."""
    n_in = systems[0].ir_summary.num_cases if systems else 0
    n_oos = max((s.oos_count for s in systems), default=0)
    lines = [
        r"\begin{table*}[htbp]",
        rf"\caption{{Comparaison expérimentale SOTA et étude d'ablation sur le benchmark Golden Niger ($N_{{\text{{in}}}}={n_in}$, $N_{{\text{{OOS}}}}={n_oos}$)}}",
        r"\label{tab:sota_comparison}",
        r"\centering",
        r"\begin{tabular}{lccccccc}",
        r"\hline",
        r"\textbf{Système / Configuration} & \textbf{Hit@1} & \textbf{Recall@5} & \textbf{MRR@5} & \textbf{nDCG@5} & \textbf{Abst.@OOS} & \textbf{Cit. Prec.} & \textbf{Lat. (ms)} \\",
        r"\hline",
    ]
    for s in systems:
        ir = s.ir_summary
        abst = f"{s.oos_abstention_rate:.2f}" if s.oos_abstention_rate is not None else "--"
        cit = f"{s.citation_precision_avg:.2f}" if s.citation_precision_avg is not None else "--"
        name = s.mode_name.replace("_", r"\_").replace("&", r"\&")
        lines.append(
            f"{name} & {ir.hit_at_1:.3f} & {ir.recall_at_5:.3f} & {ir.mrr_at_5:.3f} & "
            f"{ir.ndcg_at_5:.3f} & {abst} & {cit} & {ir.avg_latency_ms:.0f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}"])

    if stat_tests:
        notes = []
        for t in stat_tests:
            b_lbl = t.baseline_name.replace("_", r"\_")
            s_lbl = t.system_name.replace("_", r"\_")
            notes.append(
                f"{s_lbl} vs. {b_lbl} ($n={t.n_pairs}$) : "
                f"McNemar exact $p={_format_p_latex(t.mcnemar_p_value)}$ ($b={t.mcnemar_b}, c={t.mcnemar_c}$), "
                f"Wilcoxon MRR@5 $p={_format_p_latex(t.wilcoxon_p_value)}$."
            )
        lines.append(r"\vspace{2pt}")
        lines.append(r"\parbox{\textwidth}{\footnotesize " + " ".join(notes) + "}")

    lines.append(r"\end{table*}")
    return "\n".join(lines) + "\n"
