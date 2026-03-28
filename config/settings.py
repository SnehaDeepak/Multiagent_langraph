"""
config/settings.py
Pydantic-based settings — loaded from .env file.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Azure OpenAI
    azure_openai_endpoint: str
    azure_openai_api_key: str
    azure_openai_deployment: str = "gpt-4o"
    azure_openai_api_version: str = "2024-08-01-preview"

    # Azure AI Search
    azure_search_endpoint: str = ""
    azure_search_key: str = ""
    azure_search_index: str = "documents"

    # LangSmith tracing
    langchain_api_key: str = ""
    langchain_tracing_v2: bool = True
    langchain_project: str = "langgraph-multi-agent"

    # Safety settings
    max_iterations: int = 10
    hitl_enabled: bool = True
