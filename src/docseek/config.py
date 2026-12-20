"""Central settings. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(f"DOCSEEK_{name}", default)


@dataclass
class Settings:
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "150")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    rrf_k: int = field(default_factory=lambda: int(_env("RRF_K", "60")))
    batch_size: int = field(default_factory=lambda: int(_env("BATCH_SIZE", "64")))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "llama-3.1-8b-instant"))
    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "25")))
    # DOCSEEK_OFFLINE=1 swaps in the dependency-free hashing embedder (no model download)
    offline: bool = field(default_factory=lambda: _env("OFFLINE", "0") == "1")
