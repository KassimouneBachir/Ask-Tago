"""Assemblage et exécution du graphe LangGraph à 6 nœuds (Ask TAGO)."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

from ask_tago.graph.llm_client import LLMClient
from ask_tago.graph.nodes import make_nodes
from ask_tago.graph.state import AgentState, AskTagoResponse, QueryPlan, VerificationResult
from ask_tago.retrieval.hybrid import HybridLegalRetriever
from ask_tago.tools.tec_lookup import TECTariffTool

try:
    from langgraph.graph import END, START, StateGraph

    _HAS_LANGGRAPH = True
except ImportError:  # pragma: no cover
    _HAS_LANGGRAPH = False


def _route_after_guard(state: AgentState) -> str:
    if state.get("needs_rewrite", False):
        return "rewrite"
    return "synthesize"


class _FallbackGraphRunner:
    """Exécuteur séquentiel identique au StateGraph si langgraph n'est pas installé."""

    def __init__(self, nodes: Dict[str, Callable[[AgentState], AgentState]]) -> None:
        self.nodes = nodes

    def invoke(self, initial_state: AgentState) -> AgentState:
        state: AgentState = dict(initial_state)  # type: ignore[assignment]
        state.update(self.nodes["node_1_intent_and_router"](state))
        while True:
            state.update(self.nodes["node_2_hybrid_retrieval"](state))
            state.update(self.nodes["node_3_normative_guard"](state))
            if _route_after_guard(state) == "rewrite":
                state.update(self.nodes["node_4_query_rewrite"](state))
            else:
                break
        state.update(self.nodes["node_5_grounded_synthesis"](state))
        state.update(self.nodes["node_6_citation_verifier"](state))
        return state


class AskTagoAgent:
    """Façade haut niveau pilotant le workflow LangGraph à 6 nœuds (+ outils TEC / Symbolic_Calc)."""

    def __init__(
        self,
        retriever: HybridLegalRetriever,
        llm_client: LLMClient,
        tec_tool: Optional[TECTariffTool] = None,
        max_retries: int = 1,
        min_rerank_score: float = 0.15,
        top_k_context: int = 6,
        temperature: float = 0.1,
        use_reranker: bool = True,
    ) -> None:
        self.nodes = make_nodes(
            retriever=retriever,
            llm_client=llm_client,
            tec_tool=tec_tool,
            max_retries=max_retries,
            min_rerank_score=min_rerank_score,
            top_k_context=top_k_context,
            temperature=temperature,
            use_reranker=use_reranker,
        )
        self.graph: Any = self._compile_graph()

    def _compile_graph(self) -> Any:
        if not _HAS_LANGGRAPH:
            return _FallbackGraphRunner(self.nodes)

        builder = StateGraph(AgentState)
        for name, fn in self.nodes.items():
            builder.add_node(name, fn)

        builder.add_edge(START, "node_1_intent_and_router")
        builder.add_edge("node_1_intent_and_router", "node_2_hybrid_retrieval")
        builder.add_edge("node_2_hybrid_retrieval", "node_3_normative_guard")
        builder.add_conditional_edges(
            "node_3_normative_guard",
            _route_after_guard,
            {
                "rewrite": "node_4_query_rewrite",
                "synthesize": "node_5_grounded_synthesis",
            },
        )
        builder.add_edge("node_4_query_rewrite", "node_2_hybrid_retrieval")
        builder.add_edge("node_5_grounded_synthesis", "node_6_citation_verifier")
        builder.add_edge("node_6_citation_verifier", END)
        return builder.compile()

    def ask(self, question: str) -> AskTagoResponse:
        t0 = time.perf_counter()
        final_state: AgentState = self.graph.invoke({"question": question})
        elapsed = round(time.perf_counter() - t0, 3)
        return AskTagoResponse(
            question=question,
            answer=final_state.get("final_answer", ""),
            plan=final_state.get("plan", QueryPlan()),
            normative_notes=final_state.get("normative_notes", []),
            verification=final_state.get("verification", VerificationResult()),
            retrieved_chunks=final_state.get("retrieved_chunks", []),
            calc_result=final_state.get("calc_result"),
            critic_verdict=final_state.get("critic_verdict", "KEEP"),
            abstained=final_state.get("abstained", False),
            retries_used=final_state.get("retries_used", 0),
            latency_seconds=elapsed,
        )
