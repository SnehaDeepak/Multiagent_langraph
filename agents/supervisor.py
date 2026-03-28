"""
agents/supervisor.py
Supervisor agent — reads current state and decides which specialist to call next.
Uses structured output (Pydantic) to enforce routing decisions.
"""

from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from memory.state import AgentState, AgentName
from config.azure_client import get_llm


# ── Structured output schema for routing decisions ─────────────────────────
class RoutingDecision(BaseModel):
    """Supervisor's routing decision — validated by Pydantic before use."""
    next_agent: AgentName = Field(
        description="Which agent to call next. Use FINISH when the task is complete."
    )
    reasoning: str = Field(
        description="One sentence explaining why this agent was chosen."
    )


SUPERVISOR_SYSTEM_PROMPT = """You are the supervisor of a multi-agent AI system.
You coordinate a team of specialist agents to complete complex tasks.

Available agents:
- researcher: Searches the web and retrieves documents. Use for information gathering.
- analyst: Runs computations, analyses data, identifies patterns. Use after research.
- writer: Writes clear, structured summaries and reports. Use as the final step.
- FINISH: Signals that the task is complete and the final_report is ready.

Rules:
1. Always start with the researcher unless the task requires no external information.
2. Never call the same agent twice in a row unless the previous output was incomplete.
3. Choose FINISH only when final_report is non-empty and the task is fully addressed.
4. If iteration_count exceeds 8, choose FINISH to prevent infinite loops.
"""


def supervisor_node(state: AgentState) -> dict:
    """
    Supervisor node — called at the start of each routing cycle.
    Returns a partial state update: only next_agent and iteration_count.
    """
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(RoutingDecision)

    # Build context summary for the supervisor
    context = f"""
Task: {state.task}
Iterations so far: {state.iteration_count}
Research output available: {'Yes' if state.research_output else 'No'}
Analysis output available: {'Yes' if state.analysis_output else 'No'}
Final report ready: {'Yes' if state.final_report else 'No'}
Last message: {state.messages[-1].content if state.messages else 'None'}
"""

    messages = [
        SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
        HumanMessage(content=f"Based on the current state, who should act next?\n{context}"),
    ]

    decision: RoutingDecision = structured_llm.invoke(messages)

    return {
        "next_agent": decision.next_agent,
        "iteration_count": state.iteration_count + 1,
        "messages": [
            HumanMessage(
                content=f"[Supervisor] → {decision.next_agent}: {decision.reasoning}"
            )
        ],
    }


def route_after_supervisor(state: AgentState) -> AgentName:
    """
    Conditional edge function — LangGraph calls this to decide
    which node to transition to after the supervisor runs.
    """
    if state.iteration_count >= 10:
        return "FINISH"
    return state.next_agent
