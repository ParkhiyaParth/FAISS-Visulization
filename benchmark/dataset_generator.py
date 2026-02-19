"""
Synthetic Dataset Generator for FAISS Benchmarking

Generates clustered synthetic datasets with controlled properties for reproducible experiments.
"""

import numpy as np
from typing import Tuple


def generate_clustered_dataset(
    num_clusters: int,
    samples_per_cluster: int,
    dimension: int,
    separation_strength: float = 3.0,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic clustered dataset with clear cluster separation.

    This creates data with well-defined clusters, useful for benchmarking
    clustering-based indices like IVF and IVFPQ.

    Parameters
    ----------
    num_clusters : int
        Number of distinct clusters to generate
    samples_per_cluster : int
        Number of vectors per cluster
    dimension : int
        Vector dimensionality
    separation_strength : float, default=3.0
        Controls cluster separation. Higher values → more separated clusters.
        Recommended: 2.0-5.0
    random_seed : int, default=42
        Random seed for reproducibility

    Returns
    -------
    vectors : np.ndarray
        Shape (num_clusters * samples_per_cluster, dimension)
        Generated vectors as float32
    labels : np.ndarray
        Shape (num_clusters * samples_per_cluster,)
        Cluster label for each vector

    Examples
    --------
    >>> vectors, labels = generate_clustered_dataset(
    ...     num_clusters=10,
    ...     samples_per_cluster=100,
    ...     dimension=128,
    ...     separation_strength=3.0
    ... )
    >>> vectors.shape
    (1000, 128)
    """
    np.random.seed(random_seed)

    total_samples = num_clusters * samples_per_cluster
    vectors = np.zeros((total_samples, dimension), dtype=np.float32)
    labels = np.zeros(total_samples, dtype=np.int32)

    # Generate cluster centers with sufficient separation
    # Use spacing proportional to separation_strength
    cluster_centers = np.random.randn(num_clusters, dimension).astype(np.float32)
    cluster_centers *= separation_strength

    # Generate samples around each cluster center
    for cluster_idx in range(num_clusters):
        start_idx = cluster_idx * samples_per_cluster
        end_idx = start_idx + samples_per_cluster

        # Generate samples with unit variance around center
        cluster_samples = np.random.randn(samples_per_cluster, dimension).astype(
            np.float32
        )
        cluster_samples += cluster_centers[cluster_idx]

        vectors[start_idx:end_idx] = cluster_samples
        labels[start_idx:end_idx] = cluster_idx

    # Shuffle to avoid ordered clusters
    shuffle_indices = np.random.permutation(total_samples)
    vectors = vectors[shuffle_indices]
    labels = labels[shuffle_indices]

    return vectors, labels


def generate_random_dataset(
    num_samples: int, dimension: int, random_seed: int = 42
) -> np.ndarray:
    """
    Generate a random dataset with uniform distribution.

    Useful for stress-testing and worst-case analysis.

    Parameters
    ----------
    num_samples : int
        Number of vectors to generate
    dimension : int
        Vector dimensionality
    random_seed : int, default=42
        Random seed for reproducibility

    Returns
    -------
    vectors : np.ndarray
        Shape (num_samples, dimension)
        Generated vectors as float32
    """
    np.random.seed(random_seed)
    vectors = np.random.randn(num_samples, dimension).astype(np.float32)

    # Normalize to unit sphere (common in embedding spaces)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / (norms + 1e-8)

    return vectors
