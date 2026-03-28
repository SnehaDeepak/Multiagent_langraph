"""
agents/researcher.py
Research agent — gathers information using web search and document retrieval.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from memory.state import AgentState
from config.azure_client import get_llm
from tools.search_tool import bing_search
from tools.retrieval_tool import azure_search_retrieve

RESEARCHER_PROMPT = """You are a research specialist. Your job is to gather accurate,
relevant information to help complete the user's task.

Use the available tools to search the web and retrieve documents.
Return a structured research summary with sources cited.
Be concise — focus on facts directly relevant to the task.
"""


def researcher_node(state: AgentState) -> dict:
    """Researcher node — searches and retrieves, returns research_output."""
    llm = get_llm(temperature=0.1)
    llm_with_tools = llm.bind_tools([bing_search, azure_search_retrieve])

    messages = [
        SystemMessage(content=RESEARCHER_PROMPT),
        HumanMessage(content=f"Research this task thoroughly: {state.task}"),
    ]

    response = llm_with_tools.invoke(messages)

    # Handle tool calls if the LLM decided to use them
    tool_results = []
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "bing_search":
                result = bing_search.invoke(tc["args"])
                tool_results.append({"tool": "bing_search", "result": result})
            elif tc["name"] == "azure_search_retrieve":
                result = azure_search_retrieve.invoke(tc["args"])
                tool_results.append({"tool": "azure_search_retrieve", "result": result})

    # Compile research output
    research_summary = response.content
    if tool_results:
        research_summary += "\n\nSources:\n" + "\n".join(
            f"- [{r['tool']}]: {str(r['result'])[:200]}" for r in tool_results
        )

    return {
        "research_output": research_summary,
        "tool_results": state.tool_results + tool_results,
        "messages": [HumanMessage(content=f"[Researcher]: {research_summary[:500]}...")],
    }
