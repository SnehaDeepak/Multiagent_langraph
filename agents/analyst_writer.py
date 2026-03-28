"""
agents/analyst.py
Analyst agent — processes research output, identifies patterns, runs analysis.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from memory.state import AgentState
from config.azure_client import get_llm
from tools.code_tool import python_repl

ANALYST_PROMPT = """You are a data analyst. You receive research output and
extract key insights, patterns, and data points.

If computation is needed, use the python_repl tool to run calculations.
Return a structured analysis with:
1. Key findings (bullet points)
2. Data points or statistics
3. Patterns or trends identified
4. Confidence level in the analysis
"""


def analyst_node(state: AgentState) -> dict:
    """Analyst node — analyses research output, returns analysis_output."""
    llm = get_llm(temperature=0.0)
    llm_with_tools = llm.bind_tools([python_repl])

    messages = [
        SystemMessage(content=ANALYST_PROMPT),
        HumanMessage(
            content=f"Analyse this research output for the task '{state.task}':\n\n{state.research_output}"
        ),
    ]

    response = llm_with_tools.invoke(messages)

    tool_results = []
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            if tc["name"] == "python_repl":
                result = python_repl.invoke(tc["args"])
                tool_results.append({"tool": "python_repl", "result": result})

    return {
        "analysis_output": response.content,
        "tool_results": state.tool_results + tool_results,
        "messages": [HumanMessage(content=f"[Analyst]: {response.content[:500]}...")],
    }


"""
agents/writer.py
Writer agent — produces the final human-readable report.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from memory.state import AgentState
from config.azure_client import get_llm

WRITER_PROMPT = """You are a professional writer. You receive research and analysis
outputs and synthesise them into a clear, well-structured final report.

Structure your report as:
# [Task Title]
## Executive Summary (2-3 sentences)
## Key Findings
## Details
## Conclusion

Write in clear, professional language. Avoid jargon. Be concise.
"""


def writer_node(state: AgentState) -> dict:
    """Writer node — synthesises all outputs into final_report."""
    llm = get_llm(temperature=0.3)

    context = f"""
Task: {state.task}

Research findings:
{state.research_output}

Analysis:
{state.analysis_output}
"""

    messages = [
        SystemMessage(content=WRITER_PROMPT),
        HumanMessage(content=f"Write the final report based on:\n{context}"),
    ]

    response = llm.invoke(messages)

    return {
        "final_report": response.content,
        "messages": [HumanMessage(content=f"[Writer]: Final report ready.")],
    }
