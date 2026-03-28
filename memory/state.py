"""
memory/state.py
Typed state definition for the LangGraph multi-agent system.
All agents read from and write to this shared state object.
"""

from __future__ import annotations
from typing import Annotated, Sequence, Literal
from dataclasses import dataclass, field
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


# ── Which agents are available ─────────────────────────────────────────────
AgentName = Literal["supervisor", "researcher", "analyst", "writer", "FINISH"]


@dataclass
class AgentState:
    """
    Shared state object passed between all nodes in the graph.
    LangGraph merges state updates using the reducer functions defined
    in the Annotated type hints.
    """

    # Full message history — add_messages reducer appends new messages
    messages: Annotated[Sequence[BaseMessage], add_messages] = field(default_factory=list)

    # The original user task (set once, never modified)
    task: str = ""

    # Which agent the supervisor has decided to call next
    next_agent: AgentName = "supervisor"

    # Structured outputs from each specialist agent
    research_output: str = ""
    analysis_output: str = ""
    final_report: str = ""

    # Number of supervisor routing iterations (safety circuit-breaker)
    iteration_count: int = 0

    # Whether HITL approval has been granted
    human_approved: bool = False

    # Collected tool call results
    tool_results: list[dict] = field(default_factory=list)

    # Error tracking
    errors: list[str] = field(default_factory=list)
