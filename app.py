"""
app.py
FastAPI application — exposes the multi-agent graph as a REST API.

Endpoints:
  POST /invoke   — synchronous, returns full final_report
  POST /stream   — streaming, yields state updates as SSE
  POST /approve  — resumes a HITL-interrupted run
  GET  /health   — health check
"""

import uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

from graph import get_graph
from memory.state import AgentState

app = FastAPI(
    title="LangGraph Multi-Agent System",
    description="Autonomous multi-agent AI with LangGraph + Azure OpenAI",
    version="1.0.0",
)

graph = get_graph()


# ── Request / Response models ─────────────────────────────────────────────
class TaskRequest(BaseModel):
    task: str
    thread_id: str | None = None   # if None, a new thread is created


class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool = True


class TaskResponse(BaseModel):
    thread_id: str
    final_report: str
    iteration_count: int
    status: str


# ── Endpoints ─────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": "gpt-4o", "graph_nodes": list(graph.nodes.keys())}


@app.post("/invoke", response_model=TaskResponse)
def invoke(request: TaskRequest):
    """
    Synchronously run the multi-agent graph on a task.
    Returns when the graph reaches END or HITL interrupt.
    """
    thread_id = request.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = AgentState(
        task=request.task,
        messages=[HumanMessage(content=request.task)],
    )

    try:
        result = graph.invoke(initial_state, config=config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Check if we're paused at HITL
    snapshot = graph.get_state(config)
    if snapshot.next and "hitl" in str(snapshot.next):
        return TaskResponse(
            thread_id=thread_id,
            final_report="",
            iteration_count=result.get("iteration_count", 0),
            status="awaiting_human_approval — call POST /approve with thread_id",
        )

    return TaskResponse(
        thread_id=thread_id,
        final_report=result.get("final_report", ""),
        iteration_count=result.get("iteration_count", 0),
        status="complete",
    )


@app.post("/approve")
def approve(request: ApprovalRequest):
    """Resume a HITL-interrupted graph run."""
    config = {"configurable": {"thread_id": request.thread_id}}

    try:
        result = graph.invoke(
            Command(resume={"approved": request.approved}),
            config=config,
        )
        return {"status": "resumed", "final_report": result.get("final_report", "")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/stream")
def stream(request: TaskRequest):
    """Stream agent state updates as Server-Sent Events."""
    thread_id = request.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = AgentState(
        task=request.task,
        messages=[HumanMessage(content=request.task)],
    )

    def event_generator():
        for event in graph.stream(initial_state, config=config, stream_mode="updates"):
            for node_name, node_output in event.items():
                messages = node_output.get("messages", [])
                for msg in messages:
                    yield f"data: [{node_name}] {msg.content}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
