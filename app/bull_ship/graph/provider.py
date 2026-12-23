from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.bull_ship.graph.nodes import bofh_rag, buzzword_auditor, complaint_analyzer,\
                                      evidence_consolidator, excuse_synthesizer,\
                                      finalize_response, github_tool, refiner,\
                                      route_after_analysis, route_after_audit, weather_tool
from app.bull_ship.graph.state import BullShipState, EvidenceSubgraphState


def build_graph() -> CompiledStateGraph:
    """
    Build and return a compiled state graph for the application.

    Returns:
        CompiledStateGraph: The compiled state graph instance.
    """

    evidence_subgraph = build_evidence_subgraph()
    graph = StateGraph(BullShipState)
    # Nodes
    graph.add_node("complaint_analyzer", complaint_analyzer)
    graph.add_node("evidence_subgraph", evidence_subgraph)
    graph.add_node("excuse_synthesizer", excuse_synthesizer)
    graph.add_node("buzzword_auditor", buzzword_auditor)
    graph.add_node("refiner", refiner)
    graph.add_node("finalize", finalize_response)
    # Edges
    graph.add_edge(START, "complaint_analyzer")
    graph.add_conditional_edges("complaint_analyzer", route_after_analysis,
                                   {"evidence_subgraph": "evidence_subgraph",
                                    "refiner": "refiner"})
    graph.add_edge("evidence_subgraph", "excuse_synthesizer")
    graph.add_edge("excuse_synthesizer", "buzzword_auditor")
    graph.add_conditional_edges("buzzword_auditor", route_after_audit,
                                   {"refiner": "refiner",
                                    "finalize": "finalize"})
    graph.add_edge("refiner", "buzzword_auditor")
    graph.add_edge("finalize", END)
    return graph.compile()


def build_evidence_subgraph() -> CompiledStateGraph:
    """
    Build and return a compiled subgraph for the application.

    Returns:
        CompiledStateGraph: The compiled subgraph instance.
    """

    sub = StateGraph(EvidenceSubgraphState)
    # Nodes
    sub.add_node("bofh_rag", bofh_rag)
    sub.add_node("github_checker", github_tool)
    sub.add_node("weather_checker", weather_tool)
    sub.add_node("consolidator", evidence_consolidator)
    # Fan-out: Run RAG and both API tools in parallel from START
    sub.add_edge(START, "bofh_rag")
    sub.add_edge(START, "github_checker")
    sub.add_edge(START, "weather_checker")
    # Fan-in: Merge all parallel outputs into the consolidator
    sub.add_edge("bofh_rag", "consolidator")
    sub.add_edge("github_checker", "consolidator")
    sub.add_edge("weather_checker", "consolidator")
    sub.add_edge("consolidator", END)
    return sub.compile()
