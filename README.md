# LangGraph Multi-Agent System
### Autonomous agentic workflows with stateful orchestration on Azure OpenAI

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2.x-green)](https://langchain-ai.github.io/langgraph/)
[![Azure OpenAI](https://img.shields.io/badge/Azure%20OpenAI-GPT--4o-orange)](https://azure.microsoft.com/en-us/products/ai-services/openai-service)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## What this is

A production-grade multi-agent system built with LangGraph, where multiple specialized AI agents collaborate to complete complex, multi-step tasks autonomously. The system uses a **Supervisor Agent** to route tasks, **Specialist Agents** to execute them, and a **Human-in-the-Loop (HITL)** interrupt pattern for high-stakes decisions.

Built on **Azure OpenAI (GPT-4o)** with persistent state via LangGraph checkpointing, tool-use via MCP-style patterns, and observability via LangSmith.

---

## Architecture

```
User Request
     │
     ▼
┌─────────────────────────────────────────┐
│           Supervisor Agent              │
│  (StateGraph orchestrator — GPT-4o)    │
│  Routes → decides → re-routes          │
└──────┬──────────┬──────────┬───────────┘
       │          │          │
       ▼          ▼          ▼
  ┌─────────┐ ┌──────────┐ ┌──────────────┐
  │Research │ │ Analyst  │ │   Writer     │
  │ Agent   │ │  Agent   │ │   Agent      │
  │(search) │ │(compute) │ │(summarise)   │
  └────┬────┘ └────┬─────┘ └──────┬───────┘
       │           │              │
       └───────────┴──────────────┘
                   │
         ┌─────────▼──────────┐
         │   Human-in-Loop    │
         │  interrupt node    │  ← optional approval gate
         └─────────┬──────────┘
                   │
         ┌─────────▼──────────┐
         │   State Store      │
         │  (checkpointing)   │
         └────────────────────┘
```

---

## Features

- **Supervisor + Specialist pattern** — Supervisor routes tasks dynamically based on agent capability declarations
- **LangGraph StateGraph** — full stateful graph with typed state, conditional edges, and parallel node execution
- **Human-in-the-Loop (HITL)** — interrupt nodes for approval gates before irreversible actions
- **Persistent checkpointing** — conversation memory survives restarts using SQLite or Azure Cosmos DB
- **Tool use** — agents use web search, code execution, and document retrieval tools
- **MCP-style tool registration** — clean tool interface pattern for adding new capabilities
- **LangSmith tracing** — full trace visibility for every agent step and LLM call
- **Azure OpenAI** — all LLM calls route through Azure OpenAI (GPT-4o)
- **FastAPI endpoint** — expose the agent graph as a REST API

---

## Repo structure

```
langgraph-multi-agent-system/
├── agents/
│   ├── supervisor.py        # Supervisor agent — routing logic and state decisions
│   ├── researcher.py        # Research agent — web search and document retrieval
│   ├── analyst.py           # Analyst agent — computation and data analysis
│   └── writer.py            # Writer agent — summarisation and report generation
├── tools/
│   ├── search_tool.py       # Bing Search via Azure Cognitive Services
│   ├── code_tool.py         # Python code execution sandbox
│   └── retrieval_tool.py    # Azure AI Search vector retrieval
├── memory/
│   ├── checkpointer.py      # LangGraph checkpointer (SQLite + Cosmos DB)
│   └── state.py             # Typed AgentState definition
├── config/
│   ├── settings.py          # Pydantic settings — loads from .env
│   └── azure_client.py      # Azure OpenAI client setup
├── tests/
│   ├── test_supervisor.py
│   ├── test_agents.py
│   └── test_tools.py
├── notebooks/
│   └── demo_walkthrough.ipynb
├── app.py                   # FastAPI app — exposes /invoke and /stream endpoints
├── graph.py                 # Main LangGraph StateGraph definition
├── requirements.txt
├── .env.example
├── Dockerfile
└── README.md
```

---

## Quick start

```bash
git clone https://github.com/SnehaDeepak/Multiagent_langraph.git
cd Multiagent_langraph
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # fill in your Azure keys
python app.py
```

Then send a request:
```bash
curl -X POST http://localhost:8000/invoke \
  -H "Content-Type: application/json" \
  -d '{"task": "Research the latest trends in agentic AI and write a 3-paragraph summary"}'
```

---

## Environment variables

```env
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_API_VERSION=2024-08-01-preview
AZURE_SEARCH_ENDPOINT=https://your-search.search.windows.net
AZURE_SEARCH_KEY=your-search-key
AZURE_SEARCH_INDEX=your-index
LANGCHAIN_API_KEY=your-langsmith-key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=langgraph-multi-agent
```

---

## Key design decisions

**Why LangGraph over LangChain AgentExecutor?**
LangGraph gives you explicit control over the state machine — you define nodes, edges, and routing logic in code. This makes it debuggable, testable, and production-safe. AgentExecutor is a black box; LangGraph is a whiteboard you can inspect.

**Why a Supervisor pattern?**
Routing decisions belong to an LLM that understands the full task, not to hardcoded if/else. The supervisor reads the current state and decides which specialist to call next — including deciding when the task is done.

**Why HITL interrupts?**
In real deployments, agents should not act on irreversible decisions (send email, modify database, deploy code) without a human approval step. LangGraph's interrupt nodes pause execution and wait for a resume signal — this is the pattern companies like Citi and AT&T require for production agentic AI.

---

## Concepts demonstrated

| Concept | Where |
|---|---|
| StateGraph definition | `graph.py` |
| Conditional routing edges | `agents/supervisor.py` |
| HITL interrupt pattern | `graph.py` → `hitl_node` |
| Checkpointing / memory | `memory/checkpointer.py` |
| Tool use with schemas | `tools/` |
| Parallel node execution | `graph.py` → parallel branch |
| LangSmith tracing | `config/azure_client.py` |
| Streaming responses | `app.py` → `/stream` |


