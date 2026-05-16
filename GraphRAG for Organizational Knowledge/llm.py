"""
LLM and embedding factories. Requires OPENAI_API_KEY — no offline fallbacks.

Centralizing this here means every other module just calls `get_llm()` /
`get_embeddings()` and never thinks about config.
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()


def _require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        sys.stderr.write(
            "\nERROR: OPENAI_API_KEY is not set.\n"
            "This project requires a real LLM for both retrieval and answer generation.\n"
            "Set it via:  export OPENAI_API_KEY=sk-...\n"
            "Or put it in a .env file at the project root.\n\n"
        )
        sys.exit(1)


def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    _require_api_key()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model, temperature=temperature)


def get_embeddings() -> OpenAIEmbeddings:
    _require_api_key()
    return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"))
