"""
Visualization utilities for FAISS vector spaces.

Provides plotting and dimensionality reduction tools for visualizing embeddings and search results.
"""

from .plots import plot_vectors, add_query_and_neighbors
from .projection import reduce_to_2d

__all__ = [
    "plot_vectors",
    "add_query_and_neighbors",
    "reduce_to_2d",
]
