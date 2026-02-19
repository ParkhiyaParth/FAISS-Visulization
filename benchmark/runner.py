"""
Benchmark Runner for FAISS Indices

Core module for running comprehensive benchmarks on FAISS indices with multiple queries.
"""

import numpy as np
import time
import faiss
from typing import Dict, List, Tuple, Any, Optional
from .metrics import (
    compute_recall_at_k,
    compute_latency_stats,
    compute_qps,
    compute_memory_usage,
)


class BenchmarkRunner:
    """
    Professional FAISS benchmark runner.

    Supports:
    - Multi-query benchmarking
    - Ground truth comparison
    - Statistical metrics (latency, recall, QPS)
    - Memory estimation
    - Reproducible results
    """

    def __init__(self, random_seed: int = 42):
        """
        Initialize benchmark runner.

        Parameters
        ----------
        random_seed : int, default=42
            Random seed for reproducibility
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
        self.ground_truth_index = None
        self.ground_truth_vectors = None
        self.database_vectors = None
        self.query_vectors = None

    def set_ground_truth(self, vectors: np.ndarray):
        """
        Build and cache ground truth Flat index for recall computation.

        This avoids rebuilding the ground truth index for every benchmark run.

        Parameters
        ----------
        vectors : np.ndarray
            Dataset vectors (N, D) - these will be split into database and queries
        """
        # This method now just stores vectors - actual split happens in run_benchmark
        self.ground_truth_vectors = vectors

    def split_database_and_queries(
        self, vectors: np.ndarray, num_queries: int, query_fraction: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Split dataset into non-overlapping database and query sets.

        This is CRITICAL for proper evaluation - queries must not be in the database!

        Parameters
        ----------
        vectors : np.ndarray
            Full dataset (N, D)
        num_queries : int
            Number of query vectors to sample
        query_fraction : float, default=0.1
            Fraction of dataset to use as queries (as fallback)

        Returns
        -------
        database_vectors : np.ndarray
            Vectors to build indices on (N - num_queries, D)
        query_vectors : np.ndarray
            Vectors to use as queries (num_queries, D)
        """
        np.random.seed(self.random_seed)

        N = vectors.shape[0]

        # Ensure we have enough vectors
        if num_queries >= N:
            raise ValueError(
                f"Cannot use {num_queries} queries from {N} vectors. "
                f"Need at least {num_queries + 1} total vectors."
            )

        # Use at most 10% of data as queries, or requested amount
        max_queries = max(int(N * query_fraction), num_queries)
        num_queries = min(num_queries, max_queries)

        # Random shuffle indices
        indices = np.random.permutation(N)

        # Split: first num_queries for queries, rest for database
        query_indices = indices[:num_queries]
        database_indices = indices[num_queries:]

        query_vectors = vectors[query_indices].astype(np.float32)
        database_vectors = vectors[database_indices].astype(np.float32)

        return database_vectors, query_vectors

    def run_single_benchmark(
        self,
        index: faiss.Index,
        query_vectors: np.ndarray,
        k: int,
        ground_truth_index: Optional[faiss.Index] = None,
        compute_recall: bool = True,
    ) -> Dict[str, Any]:
        """
        Run benchmark on a single index configuration.

        Parameters
        ----------
        index : faiss.Index
            FAISS index to benchmark
        query_vectors : np.ndarray
            Query vectors (num_queries, dimension)
        k : int
            Number of neighbors to retrieve
        ground_truth_index : faiss.Index, optional
            Ground truth index (IndexFlatL2) for recall computation
        compute_recall : bool, default=True
            Whether to compute recall against ground truth

        Returns
        -------
        results : Dict[str, Any]
            Benchmark results containing:
            - latencies: List of per-query latencies
            - latency_stats: Dict of latency statistics
            - recall: Recall@K score (if compute_recall=True)
            - qps: Queries per second
            - num_queries: Number of queries executed
        """
        latencies = []
        all_test_indices = []
        all_ground_truth_indices = []

        # Execute queries
        for query_idx in range(query_vectors.shape[0]):
            query = query_vectors[query_idx : query_idx + 1]

            # Get ground truth FIRST (before measuring test latency)
            if compute_recall and ground_truth_index is not None:
                D_true, I_true = ground_truth_index.search(query, k)
                all_ground_truth_indices.append(I_true[0])

            # Measure latency for test index
            start_time = time.time()
            D_test, I_test = index.search(query, k)
            latency = time.time() - start_time

            latencies.append(latency)
            all_test_indices.append(I_test[0])

        # Compute metrics
        results = {
            "latencies": latencies,
            "latency_stats": compute_latency_stats(latencies),
            "qps": compute_qps(latencies),
            "num_queries": len(latencies),
        }

        # Compute recall if enabled
        if compute_recall and ground_truth_index is not None:
            ground_truth_array = np.array(all_ground_truth_indices)
            test_array = np.array(all_test_indices)
            results["recall"] = compute_recall_at_k(ground_truth_array, test_array)
        else:
            results["recall"] = None

        return results

    def run_benchmark(
        self,
        index_type: str,
        vectors: np.ndarray,
        num_queries: int,
        k: int,
        nlist: int = 50,
        nprobe: int = 10,
        m: int = 16,
        nbits: int = 8,
    ) -> Dict[str, Any]:
        """
        Run a complete benchmark for a given index configuration.

        This is the main entry point for benchmarking.

        IMPORTANT: Queries are split from database (no overlap) for proper evaluation!

        Parameters
        ----------
        index_type : str
            One of: "Flat", "IVF", "IVFPQ"
        vectors : np.ndarray
            Full dataset vectors (N, D) - will be split into database + queries
        num_queries : int
            Number of queries to sample and run
        k : int
            Number of neighbors to retrieve
        nlist : int, default=50
            Number of clusters for IVF indices
        nprobe : int, default=10
            Number of clusters to search for IVF indices
        m : int, default=16
            Number of subvectors for IVFPQ
        nbits : int, default=8
            Bits per subvector for IVFPQ

        Returns
        -------
        results : Dict[str, Any]
            Complete benchmark results including:
            - Configuration parameters
            - Latency statistics
            - Recall score
            - QPS
            - Memory usage
        """
        # Split dataset into database (for index) and queries (for testing)
        # This ensures queries are NOT in the database - proper evaluation!
        database_vectors, query_vectors = self.split_database_and_queries(
            vectors, num_queries
        )

        # Build ground truth on database vectors only
        d = database_vectors.shape[1]
        ground_truth_index = faiss.IndexFlatL2(d)
        ground_truth_index.add(database_vectors)

        # Build test index on database vectors only (same as ground truth)
        from core.index_factory import build_index

        index = build_index(index_type, database_vectors, nlist, m, nbits)

        # Set nprobe for IVF indices
        if index_type != "Flat":
            index.nprobe = nprobe

        # Run benchmark with separate query set
        bench_results = self.run_single_benchmark(
            index=index,
            query_vectors=query_vectors,
            k=k,
            ground_truth_index=ground_truth_index,
            compute_recall=True,
        )

        # Compute memory usage (based on database size)
        N, D = database_vectors.shape
        if index_type == "IVFPQ":
            memory_mb = compute_memory_usage("IVFPQ", N, D, m, nbits)
        else:
            memory_mb = compute_memory_usage(index_type, N, D)

        # Combine all results
        results = {
            "config": {
                "index_type": index_type,
                "num_database_vectors": N,
                "num_query_vectors": query_vectors.shape[0],
                "dimension": D,
                "nlist": nlist if index_type != "Flat" else None,
                "nprobe": nprobe if index_type != "Flat" else None,
                "m": m if index_type == "IVFPQ" else None,
                "nbits": nbits if index_type == "IVFPQ" else None,
                "k": k,
                "num_queries": query_vectors.shape[0],
            },
            "latency_mean": bench_results["latency_stats"]["mean"],
            "latency_p95": bench_results["latency_stats"]["p95"],
            "latency_p99": bench_results["latency_stats"]["p99"],
            "latency_std": bench_results["latency_stats"]["std"],
            "recall": bench_results["recall"],
            "qps": bench_results["qps"],
            "memory_mb": memory_mb,
            "latencies": bench_results["latencies"],  # Keep raw data for plotting
        }

        return results

    def clear_cache(self):
        """Clear cached ground truth index to free memory."""
        self.ground_truth_index = None
        self.ground_truth_vectors = None
