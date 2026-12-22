"""Settings and the project's single token counter.

Import this module before anything imports ``sentence_transformers`` so the
model cache stays inside the project folder.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True)
class Config:
    db_path: str = str(PROJECT_ROOT / "data" / "memweight.db")
    embedder: str = "minilm"
    host: str = "127.0.0.1"
    port: int = 8000
    token_budget: int = 200
    max_items: int = 10
    min_relevance: float = 0.15
    last_n: int = 10
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""  # "" means the LLM is off


def load_config() -> Config:
    """Return the defaults overridden by the MEMWEIGHT_* environment variables."""
    env = os.environ
    return Config(
        db_path=env.get("MEMWEIGHT_DB") or Config.db_path,
        embedder=env.get("MEMWEIGHT_EMBEDDER") or Config.embedder,
        host=env.get("MEMWEIGHT_HOST") or Config.host,
        port=int(env.get("MEMWEIGHT_PORT") or Config.port),
        ollama_model=env.get("MEMWEIGHT_OLLAMA_MODEL", Config.ollama_model),
    )


def count_tokens(text: str) -> int:
    """Approximate token count: words and punctuation marks."""
    return len(_TOKEN_RE.findall(text))
