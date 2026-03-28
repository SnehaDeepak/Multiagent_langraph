"""
config/azure_client.py
Centralised Azure OpenAI client setup.
All agents import from here — one place to change model/version/tracing config.
"""

import os
from functools import lru_cache
from langchain_openai import AzureChatOpenAI
from langchain_core.callbacks import LangChainTracer
from config.settings import Settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def get_llm(temperature: float = 0.0, streaming: bool = False) -> AzureChatOpenAI:
    """
    Returns a configured Azure OpenAI chat model.
    temperature=0.0 for deterministic agent routing decisions.
    temperature=0.7 for creative writing tasks.
    """
    s = get_settings()
    return AzureChatOpenAI(
        azure_endpoint=s.azure_openai_endpoint,
        azure_deployment=s.azure_openai_deployment,
        api_version=s.azure_openai_api_version,
        api_key=s.azure_openai_api_key,
        temperature=temperature,
        streaming=streaming,
        callbacks=[LangChainTracer()] if s.langchain_tracing_v2 else [],
    )
