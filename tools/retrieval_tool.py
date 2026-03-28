"""
tools/retrieval_tool.py
Azure AI Search vector retrieval tool.
"""

import os
from langchain_core.tools import tool
from langchain_community.vectorstores.azuresearch import AzureSearch
from langchain_openai import AzureOpenAIEmbeddings


def _get_vector_store() -> AzureSearch:
    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        azure_deployment="text-embedding-3-large",
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version="2024-08-01-preview",
    )
    return AzureSearch(
        azure_search_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
        azure_search_key=os.getenv("AZURE_SEARCH_KEY"),
        index_name=os.getenv("AZURE_SEARCH_INDEX", "documents"),
        embedding_function=embeddings.embed_query,
    )


@tool
def azure_search_retrieve(query: str, top_k: int = 4) -> list[dict]:
    """
    Retrieve relevant documents from Azure AI Search using vector similarity.
    Use this for internal knowledge base lookups.

    Args:
        query: The search query string.
        top_k: Number of documents to retrieve (default 4).
    """
    try:
        vs = _get_vector_store()
        docs = vs.similarity_search(query=query, k=top_k)
        return [
            {
                "content": d.page_content,
                "source": d.metadata.get("source", "unknown"),
                "score": d.metadata.get("score", 0.0),
            }
            for d in docs
        ]
    except Exception as e:
        return [{"error": str(e), "note": "Azure Search not configured — set AZURE_SEARCH_* env vars"}]


"""
tools/code_tool.py
Python REPL tool — sandboxed code execution for the analyst agent.
"""

import sys
import io
import traceback
from langchain_core.tools import tool


@tool
def python_repl(code: str) -> str:
    """
    Execute Python code and return stdout output.
    Use for calculations, data manipulation, and analysis tasks.
    Standard libraries are available. External packages are limited.

    Args:
        code: Valid Python code to execute.
    """
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()

    # Restricted globals — no file system or network access
    safe_globals = {
        "__builtins__": {
            "print": print,
            "range": range,
            "len": len,
            "sum": sum,
            "min": min,
            "max": max,
            "round": round,
            "sorted": sorted,
            "enumerate": enumerate,
            "zip": zip,
            "list": list,
            "dict": dict,
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
            "abs": abs,
        }
    }

    try:
        # Redirect stdout
        old_stdout = sys.stdout
        sys.stdout = stdout_capture
        exec(code, safe_globals)  # noqa: S102
        sys.stdout = old_stdout
        output = stdout_capture.getvalue()
        return output if output else "Code executed successfully (no output)"
    except Exception:
        sys.stdout = old_stdout if "old_stdout" in dir() else sys.stdout
        return f"Error:\n{traceback.format_exc()}"
