"""
graph.py
Main LangGraph StateGraph definition.

This is the single most important file — it wires everything together:
nodes, edges, conditional routing, HITL interrupt, and checkpointing.
"""

from __future__ import annotations
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command

from memory.state import AgentState
from agents.supervisor import supervisor_node, route_after_supervisor
from agents.researcher import researcher_node
from agents.analyst_writer import analyst_node, writer_node
from config.settings import Settings

settings = Settings()


# ── Human-in-the-Loop node ────────────────────────────────────────────────
def hitl_node(state: AgentState) -> Command:
    """
    Human-in-the-Loop interrupt node.
    Pauses execution and waits for human approval before the writer
    produces the final report. Resume by calling graph.invoke() with
    human_approved=True in the state update.
    """
    if not settings.hitl_enabled:
        return Command(goto="writer", update={"human_approved": True})

    # interrupt() pauses the graph here and surfaces the state to the caller
    approval = interrupt(
        value={
            "message": "Research and analysis complete. Review before generating final report.",
            "research_summary": state.research_output[:500],
            "analysis_summary": state.analysis_output[:500],
        }
    )

    if approval.get("approved", False):
        return Command(goto="writer", update={"human_approved": True})
    else:
        return Command(goto=END, update={"errors": ["Task rejected by human reviewer."]})


# ── Build the graph ───────────────────────────────────────────────────────
def build_graph(checkpointer=None) -> StateGraph:
    """
    Builds and compiles the multi-agent StateGraph.

    Graph flow:
    supervisor → [researcher | analyst | hitl | FINISH]
    researcher → supervisor
    analyst    → supervisor
    hitl       → [writer | END]
    writer     → supervisor  (supervisor will choose FINISH)
    """
    builder = StateGraph(AgentState)

    # ── Add nodes ─────────────────────────────────────────────────────────
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("analyst", analyst_node)
    builder.add_node("hitl", hitl_node)
    builder.add_node("writer", writer_node)

    # ── Entry point ───────────────────────────────────────────────────────
    builder.set_entry_point("supervisor")

    # ── Conditional routing from supervisor ───────────────────────────────
    builder.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "writer": "hitl",       # writer always goes through HITL first
            "FINISH": END,
        },
    )

    # ── All specialists loop back to supervisor ───────────────────────────
    builder.add_edge("researcher", "supervisor")
    builder.add_edge("analyst", "supervisor")
    builder.add_edge("writer", "supervisor")

    # ── Compile ───────────────────────────────────────────────────────────
    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["hitl"],   # pause before HITL node for human review
    )


def get_graph():
    """Returns a compiled graph with SQLite checkpointing."""
    checkpointer = SqliteSaver.from_conn_string("checkpoints.db")
    return build_graph(checkpointer=checkpointer)
