"""
Core FAISS utilities module.

Provides foundational functionality for FAISS index creation, search, and evaluation.
"""

from .embeddings import embed
from .index_factory import build_index
from .search import run_search
from .metrics import recall_at_k
from .memory import flat_memory_mb, pq_memory_mb

__all__ = [
    "embed",
    "build_index",
    "run_search",
    "recall_at_k",
    "flat_memory_mb",
    "pq_memory_mb",
]
