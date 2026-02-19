"""
Advanced Metrics Computation for FAISS Benchmarking

Provides statistical metrics including latency percentiles, QPS, and recall statistics.
"""

import numpy as np
from typing import Dict, List, Any


def compute_recall_at_k(
    ground_truth_indices: np.ndarray, test_indices: np.ndarray
) -> float:
    """
    Compute Recall@K metric.

    Measures the fraction of ground truth neighbors found in test results.

    Parameters
    ----------
    ground_truth_indices : np.ndarray
        Shape (num_queries, k). Indices from ground truth (Flat) search
    test_indices : np.ndarray
        Shape (num_queries, k). Indices from test index search

    Returns
    -------
    recall : float
        Recall@K score between 0.0 and 1.0
    """
    matches = 0
    total = ground_truth_indices.shape[0] * ground_truth_indices.shape[1]

    for i in range(ground_truth_indices.shape[0]):
        matches += len(set(ground_truth_indices[i]) & set(test_indices[i]))

    return matches / total if total > 0 else 0.0


def compute_latency_stats(latencies: List[float]) -> Dict[str, float]:
    """
    Compute comprehensive latency statistics.

    Parameters
    ----------
    latencies : List[float]
        List of query latencies in seconds

    Returns
    -------
    stats : Dict[str, float]
        Dictionary containing:
        - mean: Average latency
        - median: Median latency (P50)
        - p95: 95th percentile latency
        - p99: 99th percentile latency
        - std: Standard deviation
        - min: Minimum latency
        - max: Maximum latency
    """
    if not latencies:
        return {
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
        }

    latencies_array = np.array(latencies)

    return {
        "mean": float(np.mean(latencies_array)),
        "median": float(np.percentile(latencies_array, 50)),
        "p95": float(np.percentile(latencies_array, 95)),
        "p99": float(np.percentile(latencies_array, 99)),
        "std": float(np.std(latencies_array)),
        "min": float(np.min(latencies_array)),
        "max": float(np.max(latencies_array)),
    }


def compute_qps(latencies: List[float]) -> float:
    """
    Compute Queries Per Second (QPS).

    Parameters
    ----------
    latencies : List[float]
        List of query latencies in seconds

    Returns
    -------
    qps : float
        Queries per second (inverse of mean latency)
    """
    if not latencies:
        return 0.0

    mean_latency = np.mean(latencies)
    return 1.0 / mean_latency if mean_latency > 0 else 0.0


def compute_memory_usage(
    index_type: str, num_vectors: int, dimension: int, m: int = None, nbits: int = None
) -> float:
    """
    Estimate memory usage for FAISS index in MB.

    Parameters
    ----------
    index_type : str
        One of: "Flat", "IVF", "IVFPQ"
    num_vectors : int
        Number of vectors in the index
    dimension : int
        Vector dimensionality
    m : int, optional
        Number of subvectors for PQ (required for IVFPQ)
    nbits : int, optional
        Bits per subvector for PQ (required for IVFPQ)

    Returns
    -------
    memory_mb : float
        Estimated memory usage in megabytes
    """
    if index_type == "IVFPQ":
        if m is None or nbits is None:
            raise ValueError("m and nbits required for IVFPQ memory estimation")
        # PQ: each vector uses m bytes * (nbits/8) per byte
        return (num_vectors * m * (nbits / 8)) / (1024 * 1024)
    else:
        # Flat or IVF: full precision vectors
        return (num_vectors * dimension * 4) / (1024 * 1024)


def format_benchmark_results(
    results: Dict[str, Any], precision: int = 4
) -> Dict[str, str]:
    """
    Format benchmark results for display.

    Parameters
    ----------
    results : Dict[str, Any]
        Raw benchmark results
    precision : int, default=4
        Number of decimal places for formatting

    Returns
    -------
    formatted : Dict[str, str]
        Human-readable formatted results
    """
    formatted = {}

    for key, value in results.items():
        if isinstance(value, float):
            formatted[key] = f"{value:.{precision}f}"
        elif isinstance(value, dict):
            # Handle nested dictionaries (like latency stats)
            formatted[key] = {
                k: f"{v:.{precision}f}" if isinstance(v, float) else v
                for k, v in value.items()
            }
        else:
            formatted[key] = str(value)

    return formatted
