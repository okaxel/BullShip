import operator
from typing import Annotated, List, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class EvidenceSubgraphState(TypedDict):
    """State isolated to the parallel evidence-gathering subgraph."""

    complaint_summary: str
    target_region: str
    bofh_excuses: Annotated[List[str], operator.add]
    live_telemetry: Annotated[List[str], operator.add]
    consolidated_evidence: str


class BullShipState(TypedDict):
    """Main parent graph state."""

    # Frontend-managed chat history
    messages: Annotated[List[BaseMessage], add_messages]
    
    # Extracted intent & context
    is_followup_edit: bool
    complaint_summary: str
    target_audience: str
    target_region: str
    
    # Subgraph outputs
    bofh_excuses: Annotated[List[str], operator.add]
    live_telemetry: Annotated[List[str], operator.add]
    consolidated_evidence: str
    
    # Generation & quality loop
    draft_excuse: str
    buzzword_score: float
    buzzword_round_count: int
    audit_feedback: str
    revision_count: int
