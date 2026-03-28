"""
tools/search_tool.py
Bing Search tool via Azure Cognitive Services.
"""

import os
import requests
from langchain_core.tools import tool


@tool
def bing_search(query: str, num_results: int = 5) -> list[dict]:
    """
    Search the web using Bing Search API.
    Returns a list of {title, url, snippet} dicts.

    Args:
        query: The search query string.
        num_results: Number of results to return (default 5, max 10).
    """
    api_key = os.getenv("BING_SEARCH_API_KEY", "")
    if not api_key:
        # Fallback: return mock results for local testing without API key
        return [{"title": "Mock result", "url": "https://example.com", "snippet": f"Mock result for: {query}"}]

    endpoint = "https://api.bing.microsoft.com/v7.0/search"
    headers = {"Ocp-Apim-Subscription-Key": api_key}
    params = {"q": query, "count": min(num_results, 10), "mkt": "en-US"}

    try:
        response = requests.get(endpoint, headers=headers, params=params, timeout=10)
        response.raise_for_status()
        results = response.json().get("webPages", {}).get("value", [])
        return [
            {"title": r["name"], "url": r["url"], "snippet": r["snippet"]}
            for r in results
        ]
    except Exception as e:
        return [{"error": str(e)}]
