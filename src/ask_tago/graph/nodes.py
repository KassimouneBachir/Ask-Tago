"""Implémentation des 6 nœuds du graphe LangGraph Ask TAGO (Architecture Section IV IEEE)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set

from ask_tago.graph.llm_client import LLMClient
from ask_tago.graph.state import (
    AgentState,
    NormativeNote,
    QueryPlan,
    VerificationResult,
)
from ask_tago.retrieval.bm25_index import fold_accents
from ask_tago.retrieval.hybrid import HybridLegalRetriever
from ask_tago.retrieval.schemas import RetrievalFilters, RetrievedChunk
from ask_tago.tools.symbolic_calc import detect_and_compute
from ask_tago.tools.tec_lookup import TECTariffRow, TECTariffTool

# Mots-clés discriminants par domaine du corpus actif (29 documents : 28 RAG + TEC SQLite)
DOMAIN_KEYWORDS: Dict[str, Set[str]] = {
    "droit_affaires_societes": {
        "sarl", "sa", "sas", "snc", "scs", "gie", "ohada", "auscgie", "audcg",
        "audcif", "syscohada", "aupcap", "aupsrve", "aus", "capital social",
        "gerant", "associe", "statuts", "rccm", "tribunal de commerce",
        "concurrence", "surete", "hypotheque", "nantissement", "saisie",
        "redressement", "liquidation", "creancier", "maison de l'entreprise",
        "creation d'entreprise", "commerce", "societe", "commercant",
        "injonction", "conciliation", "cessation des paiements", "cautionnement",
        "litiges commerciaux", "chambres commerciales", "2015-08", "2019-56",
    },
    "fiscalite_niger": {
        "impot", "cgi", "tva", "bic", "isb", "its", "irpp", "imf", "patente",
        "dgi", "lfi", "loi de finances", "ordonnance 2025-44", "ordonnance 2026-45",
        "contribuable", "verification fiscale", "contentieux fiscal", "penalite",
        "exonerat", "taxe", "fiscal", "fiscale", "acompte", "declaration fiscale",
        "retenue a la source", "timbre", "enregistrement", "reclamation contentieuse",
        "credit d'impot", "redevance miniere", "contenu local", "or brut",
        "2025-44", "2026-45", "comptabilite",
    },
    "douanes_uemoa": {
        "douane", "douanes", "tec", "sh", "sh2022", "tarif exterieur",
        "droit de douane", "droits de douane", "dd", "rs", "pcs", "uemoa",
        "cedeao", "importation", "exportation", "dedouanement", "transitaire",
        "origine", "libre circulation", "droit d'etablissement", "auctmr",
        "transport de marchandises", "transporteur routier", "regime douanier",
        "regimes douaniers", "entrepot", "admission temporaire", "nomenclature",
        "cordon douanier", "valeur en douane", "caf",
    },
    "investissements_obligations": {
        "code des investissements", "agrement", "investissement", "ppp",
        "partenariat public", "marche public", "marches publics", "appel d'offres",
        "code du travail", "salaire", "licenciement", "contrat de travail",
        "cdi", "cdd", "conge", "employeur", "travailleur", "inspection du travail",
        "preavis", "periode d'essai", "securite sociale", "fonds exterieurs",
        "2014-09", "2014-502", "2016-641", "2017-80", "2018-39", "2018-40", "2019-76",
        "2012-45",
    },
}

# Indices forts d'une requête étrangère au droit des affaires/fiscal/douanier du Niger
OUT_OF_SCOPE_CUES: Set[str] = {
    "code civil francais", "mariage en france", "irs ", "form 1040", "etats-unis",
    "meteo", "temperature", "football", "recette de cuisine", "diagnostic medical",
    "posologie", "antibiotique", "python", "javascript", "bourse de paris",
    "droit marocain", "impot au maroc", "cgi du maroc", "code penal francais", "usa",
    "senegal", "senegalais", "cote d'ivoire", "ivoirien", "en france", "francais",
    "garde a vue", "code penal", "procedure penale", "divorce", "garde d'enfants",
    "code de la famille", "droit constitutionnel", "dissolution du parlement",
    "canada", "quebec", "rgpd", "union europeenne", "bce", "new york", "sec ",
    "droit maritime international", "oms",
}

HS_CODE_RE = re.compile(r"\b(\d{4}\.\d{2}\.\d{2}\.\d{2}|\d{4}\.\d{2}\.\d{2}|\d{4}\.\d{2}|\d{2}\.\d{2})\b")
ARTICLE_REF_RE = re.compile(r"\b(?:article|art\.?)\s+(\d+(?:er|ère)?(?:\s*(?:bis|ter|quater))?)\b", re.IGNORECASE)
SOURCE_TAG_RE = re.compile(r"\[SOURCE_(\d+)\]")

ABSTENTION_MESSAGE = (
    "Abstention contrôlée : cette question sort du périmètre du corpus actif Ask TAGO "
    "(droit des affaires OHADA, fiscalité CGI/LFI 2026 du Niger, douanes Niger/UEMOA et "
    "TEC SH2022, investissements, marchés publics, PPP et Code du Travail). "
    "Aucune disposition officielle applicable n'a été retenue avec une confiance suffisante."
)

SYSTEM_PROMPT_SYNTHESIS = """Tu es Ask TAGO, un assistant juridique, fiscal et douanier spécialisé dans le droit applicable au Niger (Actes uniformes OHADA, Code Général des Impôts et Loi de Finances 2026 du Niger, Code des Douanes National/UEMOA et TEC SH2022, Code des Investissements et Code du Travail).

RÈGLES STRICTES DE RIGUEUR ET DE TRAÇABILITÉ :
1. Réponds UNIQUEMENT à partir des extraits numérotés [SOURCE_1], [SOURCE_2], ... fournis ci-dessous (et, s'il est présent, du résultat déterministe de calcul).
2. Pour CHAQUE règle, taux, montant, délai ou condition juridique que tu énonces, cite immédiatement sa source entre crochets exacts : [SOURCE_1], [SOURCE_2], etc.
3. Respecte la hiérarchie des normes indiquée dans les notes normatives (ex. : dérogation nationale nigérienne du Décret 2014-503 sur le capital social de la SARL ; primauté de la LFI 2026 / 1re Rectification 2026-45 sur les dispositions antérieures).
4. Si une information demandée n'apparaît pas dans les extraits fournis, écris explicitement : « Information absente du corpus actif sur ce point précis » — n'invente jamais d'article, de taux ou de montant.
5. Rédige en français juridique clair, précis et directement exploitable par un entrepreneur, juriste ou fiscaliste."""


def make_nodes(
    retriever: HybridLegalRetriever,
    llm_client: LLMClient,
    tec_tool: Optional[TECTariffTool] = None,
    max_retries: int = 1,
    min_rerank_score: float = 0.15,
    top_k_context: int = 6,
    temperature: float = 0.1,
    use_reranker: bool = True,
):
    """Instancie les 6 nœuds liés au retriever hybride, aux outils déterministes et au LLM."""

    def node_1_intent_and_router(state: AgentState) -> AgentState:
        """Nœud 1 : Détection de domaine(s), codes SH/articles, hors-périmètre et décomposition."""
        question = state["question"].strip()
        q_norm = fold_accents(question).lower()

        domain_scores: Dict[str, int] = {}
        for dom, keywords in DOMAIN_KEYWORDS.items():
            hits = sum(1 for kw in keywords if kw in q_norm)
            if hits > 0:
                domain_scores[dom] = hits

        hs_codes = HS_CODE_RE.findall(question)
        if hs_codes:
            domain_scores["douanes_uemoa"] = domain_scores.get("douanes_uemoa", 0) + 3

        articles = ARTICLE_REF_RE.findall(question)
        ranked_domains = [d for d, _ in sorted(domain_scores.items(), key=lambda x: x[1], reverse=True)]
        selected_domains = ranked_domains[:2]
        is_multi = len(selected_domains) >= 2

        explicit_oos = any(cue in q_norm for cue in OUT_OF_SCOPE_CUES)
        has_foreign_law_cue = any(
            fc in q_norm
            for fc in (
                "senegal", "senegalais", "cote d'ivoire", "ivoirien", "droit marocain",
                "cgi du maroc", "impot au maroc", "en france", "code civil francais",
                "code penal", "procedure penale", "garde a vue", "divorce",
                "garde d'enfants", "code de la famille", "droit constitutionnel",
                "canada", "quebec", "rgpd", "union europeenne", "irs ", "form 1040",
                "droit maritime international",
            )
        )
        has_niger_anchor = any(a in q_norm for a in ("niger", "ohada", "uemoa", "cedeao"))
        no_legal_cue = not selected_domains and not hs_codes and not articles
        is_oos_candidate = (
            has_foreign_law_cue
            or (explicit_oos and not has_niger_anchor and not hs_codes)
            or no_legal_cue
        )

        jurisdictions: List[str] = []
        if "droit_affaires_societes" in selected_domains:
            jurisdictions.append("OHADA")
        if "douanes_uemoa" in selected_domains:
            jurisdictions.append("UEMOA")
        if any(d in selected_domains for d in ("fiscalite_niger", "investissements_obligations")) or "niger" in q_norm:
            jurisdictions.append("Niger")

        sub_queries = [question]
        if is_multi:
            sub_queries = [f"{question} ({dom.replace('_', ' ')})" for dom in selected_domains]

        plan = QueryPlan(
            domains=selected_domains,
            jurisdictions=jurisdictions,
            sub_queries=sub_queries,
            detected_hs_codes=hs_codes,
            detected_articles=articles,
            is_multi_domain=is_multi,
            is_out_of_scope_candidate=is_oos_candidate,
        )
        return {
            "plan": plan,
            "active_queries": sub_queries,
            "strict_domain_filter": len(selected_domains) == 1 and not is_oos_candidate,
            "retries_used": 0,
            "needs_rewrite": False,
            "abstained": False,
            "critic_verdict": "KEEP",
            "tec_rows": [],
            "calc_result": None,
        }

    def node_2_hybrid_retrieval(state: AgentState) -> AgentState:
        """Nœud 2 : Recherche hybride RAG + appel déterministe à l'outil SQLite TEC SH2022."""
        plan = state["plan"]
        queries = state.get("active_queries") or [state["question"]]
        strict = state.get("strict_domain_filter", False)

        # 2a. Court-circuit / outil déterministe SQLite pour les codes SH exacts (Voie A)
        tec_rows: List[TECTariffRow] = []
        tec_chunk: Optional[RetrievedChunk] = None
        if tec_tool is not None and tec_tool.is_available and plan.detected_hs_codes:
            for code in plan.detected_hs_codes[:3]:
                tec_rows.extend(tec_tool.lookup_by_code(code, limit=5))
            if tec_rows:
                tec_chunk = tec_tool.format_as_chunk(
                    tec_rows, query_label=plan.detected_hs_codes[0]
                )

        # Si la question est clairement hors périmètre (sans code SH), éviter un coût CPU inutile
        if plan.is_out_of_scope_candidate and tec_chunk is None and not use_reranker:
            return {"retrieved_chunks": [], "tec_rows": []}

        # 2b. Recherche hybride sur les 28 textes juridiques (BM25 + Qdrant + RRF + Reranker)
        merged: Dict[str, RetrievedChunk] = {}
        for idx, sub_q in enumerate(queries):
            dom_filter = None
            if strict and plan.domains:
                dom_filter = plan.domains[0]
            elif plan.is_multi_domain and idx < len(plan.domains):
                dom_filter = plan.domains[idx]

            filters = RetrievalFilters(domain=dom_filter) if dom_filter else None
            hits = retriever.retrieve(
                query=sub_q,
                filters=filters,
                top_k=top_k_context,
                use_reranker=use_reranker,
            )
            for h in hits:
                prev = merged.get(h.chunk_id)
                if prev is None or h.final_score > prev.final_score:
                    merged[h.chunk_id] = h

        ordered = sorted(merged.values(), key=lambda c: c.final_score, reverse=True)
        if tec_chunk is not None:
            ordered = [tec_chunk] + [c for c in ordered if c.chunk_id != tec_chunk.chunk_id]
        ordered = ordered[:top_k_context]
        return {"retrieved_chunks": ordered, "tec_rows": tec_rows}

    def node_3_normative_guard(state: AgentState) -> AgentState:
        """Nœud 3 : Garde-fou hiérarchique, temporel (LFI 2026) et porte KEEP/REWRITE/ABSTAIN."""
        plan = state["plan"]
        chunks = state.get("retrieved_chunks", [])
        tec_rows = state.get("tec_rows", [])
        retries_used = state.get("retries_used", 0)
        notes: List[NormativeNote] = []

        has_tec_tool_hit = any(c.chunk_type == "tariff_tool" for c in chunks)
        top_score = chunks[0].final_score if chunks else 0.0
        has_rerank = bool(chunks and chunks[0].rerank_score is not None)

        # Hors-périmètre explicite : abstention immédiate sauf si preuve neuronale très forte
        if plan.is_out_of_scope_candidate and not has_tec_tool_hit:
            if (not chunks) or (not has_rerank) or (top_score < 0.70):
                return {
                    "normative_notes": notes,
                    "critic_verdict": "ABSTAIN",
                    "needs_rewrite": False,
                    "abstained": True,
                    "calc_result": None,
                }

        weak_evidence = (not has_tec_tool_hit) and (
            (not chunks) or (has_rerank and top_score < min_rerank_score)
        )
        if weak_evidence:
            if retries_used < max_retries:
                return {
                    "normative_notes": notes,
                    "critic_verdict": "REWRITE",
                    "needs_rewrite": True,
                    "abstained": False,
                }
            return {
                "normative_notes": notes,
                "critic_verdict": "ABSTAIN",
                "needs_rewrite": False,
                "abstained": True,
                "calc_result": None,
            }

        titles_lower = " ".join(c.document_title.lower() for c in chunks)
        if "2014-503" in titles_lower and "auscgie" in titles_lower:
            notes.append(
                NormativeNote(
                    rule_type="derogation_nationale_ohada",
                    message=(
                        "Dérogation nationale détectée : le Décret nigérien n°2014-503 fixe le capital "
                        "minimum de la SARL au Niger à 100 000 FCFA (en application de l'art. 311 AUSCGIE)."
                    ),
                )
            )
        if "2026-45" in titles_lower or "2025-44" in titles_lower:
            notes.append(
                NormativeNote(
                    rule_type="primaute_fiscale_2026",
                    message=(
                        "Règle de primauté temporelle : l'Ordonnance n°2025-44 (LFI 2026) et sa "
                        "1re Rectification (Ordonnance n°2026-45) prévalent sur toute disposition fiscale antérieure."
                    ),
                )
            )
        if has_tec_tool_hit or any(c.chunk_type == "tariff_group" for c in chunks):
            notes.append(
                NormativeNote(
                    rule_type="nomenclature_tec_sh2022",
                    message="Données tarifaires TEC SH2022 extraites de manière déterministe (US, DD %, RS 1 %, PCS 0,8 %, PC 0,5 %).",
                )
            )

        # Calcul symbolique déterministe (TVA, ISB/IMF, droits de douane) si montant détecté
        calc_res = detect_and_compute(state["question"], tec_rows=tec_rows or None)

        return {
            "normative_notes": notes,
            "critic_verdict": "KEEP",
            "needs_rewrite": False,
            "abstained": False,
            "calc_result": calc_res,
        }

    def node_4_query_rewrite(state: AgentState) -> AgentState:
        """Nœud 4 : Reformulation conditionnelle et élargissement des filtres (max_retries)."""
        question = state["question"]
        plan = state["plan"]
        retries = state.get("retries_used", 0) + 1

        extras = []
        if plan.detected_hs_codes:
            extras.append("Tarif Extérieur Commun TEC SH2022 " + " ".join(plan.detected_hs_codes))
        if plan.detected_articles:
            extras.append(" ".join(f"Article {a}" for a in plan.detected_articles))
        rewritten = f"{question} {' '.join(extras)}".strip()

        return {
            "active_queries": [rewritten],
            "strict_domain_filter": False,
            "retries_used": retries,
            "needs_rewrite": False,
        }

    def node_5_grounded_synthesis(state: AgentState) -> AgentState:
        """Nœud 5 : Synthèse juridique ancrée dans les extraits [SOURCE_i], notes et calculs."""
        if state.get("abstained", False):
            return {"draft_answer": ABSTENTION_MESSAGE}

        question = state["question"]
        chunks = state.get("retrieved_chunks", [])
        notes = state.get("normative_notes", [])
        calc_res = state.get("calc_result")

        if not chunks:
            return {"draft_answer": ABSTENTION_MESSAGE, "abstained": True}

        context_blocks = []
        for i, c in enumerate(chunks, start=1):
            year_lbl = c.effective_year or "n.d."
            context_blocks.append(
                f"[SOURCE_{i}] {c.document_title} ({year_lbl}) | {c.hierarchy_path} | p.{c.page_start}-{c.page_end}\n"
                f"{c.text}"
            )

        notes_block = ""
        if notes:
            notes_block = "\nNOTES NORMATIVES À RESPECTER :\n" + "\n".join(f"- {n.message}" for n in notes) + "\n"

        calc_block = ""
        if calc_res is not None:
            calc_block = f"\nRÉSULTAT DU CALCUL SYMBOLIQUE DÉTERMINISTE (À REPRENDRE TEL QUEL) :\n- {calc_res.summary}\n"

        user_prompt = (
            f"QUESTION DE L'UTILISATEUR :\n{question}\n"
            f"{notes_block}"
            f"{calc_block}\n"
            f"EXTRAITS OFFICIELS DU CORPUS ACTIF :\n\n"
            + "\n\n---\n\n".join(context_blocks)
        )

        draft = llm_client.generate(
            system_prompt=SYSTEM_PROMPT_SYNTHESIS,
            user_prompt=user_prompt,
            temperature=temperature,
        )
        return {"draft_answer": draft}

    def node_6_citation_verifier(state: AgentState) -> AgentState:
        """Nœud 6 : Audit déterministe des citations [SOURCE_i] et ajout du bloc Références."""
        draft = state.get("draft_answer", "").strip()
        if state.get("abstained", False):
            return {
                "verification": VerificationResult(
                    total_citations_found=0,
                    verified_citations=0,
                    unverified_citations=[],
                    citation_precision=1.0,
                    is_grounded=True,
                    warning_note="Abstention contrôlée (hors périmètre ou preuves insuffisantes).",
                ),
                "final_answer": draft or ABSTENTION_MESSAGE,
            }

        chunks = state.get("retrieved_chunks", [])
        calc_res = state.get("calc_result")
        max_idx = len(chunks)

        cited_ids = [int(m) for m in SOURCE_TAG_RE.findall(draft)]
        unique_cited = sorted(set(cited_ids))
        valid_cited = [i for i in unique_cited if 1 <= i <= max_idx]
        invalid_cited = [f"SOURCE_{i}" for i in unique_cited if i < 1 or i > max_idx]

        total_found = len(unique_cited)
        verified_count = len(valid_cited)
        precision = (verified_count / total_found) if total_found > 0 else (1.0 if not chunks else 0.0)
        is_grounded = (len(invalid_cited) == 0) and (verified_count > 0 or not chunks)

        warning = None
        if invalid_cited:
            warning = f"Citations hors contexte détectées et signalées : {', '.join(invalid_cited)}."
        elif chunks and total_found == 0:
            warning = "Aucune balise [SOURCE_i] explicite détectée dans la synthèse."

        verification = VerificationResult(
            total_citations_found=total_found,
            verified_citations=verified_count,
            unverified_citations=invalid_cited,
            citation_precision=round(precision, 4),
            is_grounded=is_grounded,
            warning_note=warning,
        )

        refs_to_show = valid_cited if valid_cited else list(range(1, min(4, max_idx + 1)))
        ref_lines = []
        for idx in refs_to_show:
            c = chunks[idx - 1]
            year_lbl = c.effective_year or "n.d."
            ref_lines.append(
                f"- **[SOURCE_{idx}]** {c.document_title} ({year_lbl}) — *{c.hierarchy_path}* (p. {c.page_start}–{c.page_end})"
            )

        final_parts = [draft]
        if calc_res is not None:
            final_parts.append(f"\n> **Calcul vérifié (Symbolic_Calc)** : {calc_res.summary}")
        if warning:
            final_parts.append(f"\n> **Audit de fidélité** : {warning}")
        if ref_lines:
            final_parts.append("\n### Références juridiques vérifiées\n" + "\n".join(ref_lines))

        return {
            "verification": verification,
            "final_answer": "\n".join(final_parts),
        }

    return {
        "node_1_intent_and_router": node_1_intent_and_router,
        "node_2_hybrid_retrieval": node_2_hybrid_retrieval,
        "node_3_normative_guard": node_3_normative_guard,
        "node_4_query_rewrite": node_4_query_rewrite,
        "node_5_grounded_synthesis": node_5_grounded_synthesis,
        "node_6_citation_verifier": node_6_citation_verifier,
    }
