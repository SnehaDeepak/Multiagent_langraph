"""
memory/checkpointer.py
Checkpointing strategy — SQLite for local dev, Azure Cosmos DB for production.

LangGraph checkpointers persist the full graph state after every node execution.
This means:
  - Conversations survive process restarts
  - HITL interrupts can be resumed hours later
  - You can replay any step for debugging
"""

import os
from langgraph.checkpoint.sqlite import SqliteSaver


def get_checkpointer():
    """
    Returns the appropriate checkpointer based on environment.
    - Local dev: SQLite (zero config)
    - Production: extend this to use Azure Cosmos DB or PostgreSQL
    """
    db_path = os.getenv("CHECKPOINT_DB_PATH", "checkpoints.db")
    return SqliteSaver.from_conn_string(db_path)


# ── How to use checkpoints ────────────────────────────────────────────────
# Each conversation needs a unique thread_id.
# Pass it in the config dict:
#
#   config = {"configurable": {"thread_id": "user-123-session-456"}}
#   graph.invoke(state, config=config)
#
# To resume after a HITL interrupt:
#   graph.invoke(Command(resume={"approved": True}), config=config)
#
# To inspect state at any point:
#   snapshot = graph.get_state(config)
#   print(snapshot.values)   # full AgentState
#   print(snapshot.next)     # which node runs next
#
# To replay from a specific checkpoint:
#   history = list(graph.get_state_history(config))
#   past_config = history[2].config   # 3 steps ago
#   graph.invoke(None, config=past_config)
