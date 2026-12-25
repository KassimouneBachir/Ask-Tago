"""État typé et schémas Pydantic du graphe LangGraph à 6 nœuds (Ask TAGO)."""

from __future__ import annotations

from typing import List, Optional, TypedDict

from pydantic import BaseModel, Field

from ask_tago.retrieval.schemas import RetrievedChunk
from ask_tago.tools.symbolic_calc import CalculationResult
from ask_tago.tools.tec_lookup import TECTariffRow


class QueryPlan(BaseModel):
    """Plan de routage produit par le Nœud 1 (Intent & Domain Router)."""

    domains: List[str] = Field(default_factory=list)
    jurisdictions: List[str] = Field(default_factory=list)
    sub_queries: List[str] = Field(default_factory=list)
    detected_hs_codes: List[str] = Field(default_factory=list)
    detected_articles: List[str] = Field(default_factory=list)
    is_multi_domain: bool = False
    is_out_of_scope_candidate: bool = False


class NormativeNote(BaseModel):
    """Annotation juridique produite par le Nœud 3 (Normative Guard / Context Critic)."""

    rule_type: str
    message: str


class VerificationResult(BaseModel):
    """Bilan d'audit produit par le Nœud 6 (Citation & Faithfulness Verifier)."""

    total_citations_found: int = 0
    verified_citations: int = 0
    unverified_citations: List[str] = Field(default_factory=list)
    citation_precision: float = 1.0
    is_grounded: bool = True
    warning_note: Optional[str] = None


class AskTagoResponse(BaseModel):
    """Réponse finale structurée renvoyée par l'agent Ask TAGO."""

    question: str
    answer: str
    plan: QueryPlan
    normative_notes: List[NormativeNote] = Field(default_factory=list)
    verification: VerificationResult
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    calc_result: Optional[CalculationResult] = None
    critic_verdict: str = "KEEP"  # KEEP | REWRITE | ABSTAIN
    abstained: bool = False
    retries_used: int = 0
    latency_seconds: float = 0.0


class AgentState(TypedDict, total=False):
    """État partagé circulant entre les nœuds du graphe LangGraph."""

    question: str
    plan: QueryPlan
    active_queries: List[str]
    strict_domain_filter: bool
    retrieved_chunks: List[RetrievedChunk]
    tec_rows: List[TECTariffRow]
    calc_result: Optional[CalculationResult]
    normative_notes: List[NormativeNote]
    critic_verdict: str
    needs_rewrite: bool
    abstained: bool
    retries_used: int
    draft_answer: str
    verification: VerificationResult
    final_answer: str
