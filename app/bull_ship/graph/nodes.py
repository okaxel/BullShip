from typing import Literal

from langgraph.config import get_stream_writer
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.bull_ship.llm.manager import ModelManager
from app.bull_ship.graph.state import BullShipState, EvidenceSubgraphState
from app.bull_ship.graph.types import IntentAnalysis, AuditDecision
from app.bull_ship.rag.endpoints import search as rag_search
from app.bull_ship.tools.buzzword_density import calculate_buzzword_density
from app.bull_ship.tools.github_status import check_github_status
from app.bull_ship.tools.weather_status import check_local_weather_disruption


def bofh_rag(state: EvidenceSubgraphState) -> dict:
    """Node 1: Retrieves BOFH excuses based on the complaint summary.
    This node uses a RAG approach to fetch relevant BOFH excuses from the knowledge base.
    
    Args:
        state (EvidenceSubgraphState): The current state of the evidence subgraph, containing the
        complaint summary and other relevant information.

    Returns:
        dict: A dictionary containing the retrieved BOFH excuses.
    """

    writer = get_stream_writer()
    writer({'step' : 'RAG search', 'message' : 'Searching for the excuses.'})
    data = rag_search(state["complaint_summary"])
    excuses = [e[0] for e in data]
    writer({'step' : 'RAG search', 'message' : f'{len(excuses)} excuses found.'})
    return {"bofh_excuses": excuses}


def buzzword_auditor(state: BullShipState) -> dict:
    """Node 4: Runs the Buzzword Density Counter tool and evaluates corporate polish.
    
    Args:
        state (BullShipState): The current state of the main graph, containing the chat history
        and other relevant information.

    Returns:
        dict: A dictionary containing the buzzword density score and audit feedback.
    """

    writer = get_stream_writer()
    writer({'step' : 'Buzzword audit', 'message' : 'Buzzword audit started.'})
    draft = state["draft_excuse"]
    score = calculate_buzzword_density(draft)
    auditor_llm = ModelManager.get_llm().with_structured_output(AuditDecision)
    prompt = [
        SystemMessage(content=(
            "You audit corporate excuses. The buzzword density score should ideally be above 5.0%. "
            "Check if the message is polite, hides obvious BOFH sarcasm, and uses strong technical jargon."
        )),
        HumanMessage(content=f"Buzzword Density: {score}%\n\nDraft Excuse:\n{draft}")
    ]
    decision = auditor_llm.invoke(prompt)
    feedback = decision.feedback
    buzzword_round_count = state.get("buzzword_round_count", 0)
    if score < 5.0:
        feedback += f" (Current buzzword density is only {score}%. Inject terms like asynchronous, upstream, latency, or pipeline.)"
    writer({'step' : 'Buzzword audit', 'message' : f'Buzzword audit finished with a score {score:.2f}.'})
    return {
        "buzzword_score": score,
        "audit_feedback": "" if (decision.passed and score >= 5.0 or buzzword_round_count > 0) else feedback,
        "buzzword_round_count": buzzword_round_count + 1
    }


def complaint_analyzer(state: BullShipState) -> dict:

    """Node 1: Analyzes latest message & history to detect new complaint vs. follow-up tweak.
    
    Args:
        state (BullShipState): The current state of the main graph, containing the chat history
        and other relevant information.

    Returns:
        dict: A dictionary containing the analysis results.
    """

    writer = get_stream_writer()
    writer({'step' : 'Complaint analyzer', 'message' : 'Complaint analysis started.'})
    analyzer_llm = ModelManager.get_llm().with_structured_output(IntentAnalysis)
    has_prior_ai_message = any(isinstance(m, AIMessage) for m in state["messages"])
    latest_user_msg = state["messages"][-1].content
    prompt = [
        SystemMessage(content=(
            "Analyze the user's latest message in the context of the chat history. "
            f"Prior assistant messages exist: {has_prior_ai_message}. "
            "Determine if the user is asking to modify the previous excuse or submitting a new complaint."
        )),
        HumanMessage(content=f"Latest message: {latest_user_msg}")
    ]
    analysis = analyzer_llm.invoke(prompt)
    previous_draft = ""
    if analysis.is_followup_edit and has_prior_ai_message:
        for m in reversed(state["messages"]):
            if isinstance(m, AIMessage):
                previous_draft = m.content
                break
    writer({'step' : 'Complaint analyzer', 'message' : 'Complaint analysis finished.'})
    return {
        "is_followup_edit": analysis.is_followup_edit and has_prior_ai_message,
        "complaint_summary": analysis.complaint_summary,
        "target_audience": analysis.target_audience,
        "target_region": analysis.target_region,
        "draft_excuse": previous_draft,
        "audit_feedback": latest_user_msg if analysis.is_followup_edit else "",
        "revision_count": 0
    }


def evidence_consolidator(state: EvidenceSubgraphState) -> dict:
    """Node 4: Consolidates all gathered evidence into a single string for the excuse synthesizer.

    Args:
        state (EvidenceSubgraphState): The current state of the evidence subgraph, containing the
        complaint summary and other relevant information.

    Returns:
        dict: A dictionary containing the consolidated evidence string.
    """

    writer = get_stream_writer()
    writer({'step' : 'Evidence consolidator', 'message' : 'Evidence consolidation started.'})
    bofh_text = "\n".join(f"- {e}" for e in state.get("bofh_excuses", []))
    telemetry_text = "\n".join(f"- {t}" for t in state.get("live_telemetry", []))
    
    combined = (
        f"Classic BOFH Lore:\n{bofh_text}\n\n"
        f"Live Infrastructure & Weather Telemetry:\n{telemetry_text}"
    )
    writer({'step' : 'Evidence consolidator', 'message' : 'Evidence consolidation finished.'})
    return {"consolidated_evidence": combined}


def excuse_synthesizer(state: BullShipState) -> dict:
    """Node 3: Drafts a corporate-friendly excuse blending BOFH lore and live telemetry.

    Args:
        state (BullShipState): The current state of the main graph, containing the chat history
        and other relevant information.

    Returns:
        dict: A dictionary containing the synthesized excuse.
    """

    writer = get_stream_writer()
    writer({'step' : 'Excuse synthesizer', 'message' : 'Excuse synthesis started.'})
    prompt = [
        SystemMessage(content=(
            "You are BullShip, an elite corporate communications assistant. "
            "Write a polite, believable, jargon-rich excuse message for a colleague to send. "
            "Blend the provided BOFH technical lore with the live telemetry so it sounds authentic "
            "and deflects personal blame gracefully. Output ONLY the excuse message."
        )),
        HumanMessage(content=(
            f"Target Audience: {state['target_audience']}\n"
            f"Incoming Complaint: {state['complaint_summary']}\n\n"
            f"Gathered Evidence:\n{state['consolidated_evidence']}"
        ))
    ]
    response = ModelManager.get_llm().invoke(prompt)
    writer({'step' : 'Excuse synthesizer', 'message' : 'Excuse synthesis finished.'})
    return {"draft_excuse": response.content}


def finalize_response(state: BullShipState) -> dict:
    """Node 6: Appends the final approved excuse to the chat history for the frontend.
    
    Args:
        state (BullShipState): The current state of the main graph, containing the chat history
        and other relevant information.

    Returns:
        dict: A dictionary containing the final approved excuse.
    """

    return {"messages": [AIMessage(content=state["draft_excuse"])]}


def github_tool(state: EvidenceSubgraphState) -> dict:
    """Node 2: Checks the status of GitHub services to gather live telemetry.

    Args:
        state (EvidenceSubgraphState): The current state of the evidence subgraph, containing the
        complaint summary and other relevant information.

    Returns:
        dict: A dictionary containing the live telemetry data.
    """

    writer = get_stream_writer()
    writer({'step' : 'GitHub tool', 'message' : 'Checking GitHub status.'})
    status = check_github_status.invoke({})
    return {"live_telemetry": [status]}


def refiner(state: BullShipState) -> dict:
    """Node 5: Polishes the draft based on auditor feedback or user follow-up instructions.
    
    Args:
        state (BullShipState): The current state of the main graph, containing the chat history
        and other relevant information.

    Returns:
        dict: A dictionary containing the revised draft and revision count.
    """

    writer = get_stream_writer()
    writer({'step' : 'Refiner', 'message' : 'Refining the excuse...'})
    prompt = [SystemMessage(content=(
        "Rewrite the excuse message below based on the provided feedback/instructions. "
        "Maintain a professional, believable tone. Output ONLY the revised message."
        )),
    HumanMessage(content=(f"Current Draft:\n{state['draft_excuse']}\n\n"
                          f"Instructions / Feedback:\n{state['audit_feedback']}"
                          ))
    ]
    response = ModelManager.get_llm().invoke(prompt)
    writer({'step' : 'Refiner', 'message' : 'Excuse refined...'})
    return {"draft_excuse": response.content,
            "revision_count": state.get("revision_count", 0) + 1}


def route_after_analysis(state: BullShipState) -> Literal["evidence_subgraph", "refiner"]:
    """Routes follow-up edits directly to refiner; new complaints go to the evidence subgraph.
    
    Args:
        state (BullShipState): The current state of the main graph, containing the chat history
        and other relevant information.

    Returns:
        Literal["evidence_subgraph", "refiner"]: The next node to route the message to.
    """

    if state["is_followup_edit"]:
        return "refiner"
    return "evidence_subgraph"


def route_after_audit(state: BullShipState) -> Literal["refiner", "finalize"]:
    """Loops back to refiner up to 2 times if audit feedback exists.
    
    Args:
        state (BullShipState): The current state of the main graph, containing the chat history
        and other relevant information.

    Returns:
        Literal["refiner", "finalize"]: The next node to execute.
    """

    if state["audit_feedback"] != "" and state["revision_count"] < 2:
        return "refiner"
    return "finalize"


def weather_tool(state: EvidenceSubgraphState) -> dict:
    """Node 3: Checks the local weather conditions for disruption.

    Args:
        state (EvidenceSubgraphState): The current state of the evidence subgraph, containing the
        complaint summary and other relevant information.

    Returns:
        dict: A dictionary containing the weather disruption information.
    """

    writer = get_stream_writer()
    writer({'step' : 'Weather tool', 'message' : f'Checking weather for {state["target_region"]}.'})
    weather = check_local_weather_disruption.invoke({"region": state["target_region"]})
    return {"live_telemetry": [weather]}
