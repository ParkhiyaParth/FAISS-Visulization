"""
Parameter Sweeper for FAISS Index Optimization

Automates parameter sweeps to find optimal configurations for recall/latency tradeoffs.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from .runner import BenchmarkRunner
import streamlit as st


def get_valid_m_values(dimension: int, max_m: int = 64) -> List[int]:
    """
    Get valid m values for Product Quantization.

    m must be a divisor of the vector dimension.

    Parameters
    ----------
    dimension : int
        Vector dimensionality
    max_m : int, default=64
        Maximum m value to consider

    Returns
    -------
    valid_m_values : List[int]
        List of valid m values (divisors of dimension)

    Examples
    --------
    >>> get_valid_m_values(128)
    [4, 8, 16, 32, 64]
    >>> get_valid_m_values(384)
    [4, 6, 8, 12, 16, 24, 32, 48, 64]
    """
    valid_m = []

    # Find all divisors of dimension up to max_m
    # We only check up to the smaller of max_m or dimension
    search_limit = min(dimension + 1, max_m + 1)

    for m in range(1, search_limit):
        if dimension % m == 0:
            valid_m.append(m)

    # Also include max_m if it divides dimension evenly
    if max_m <= dimension and dimension % max_m == 0 and max_m not in valid_m:
        valid_m.append(max_m)

    # Filter to reasonable range (typically 4-max_m)
    # Keep values >= 4 for practical PQ usage
    valid_m = [m for m in valid_m if 4 <= m <= max_m]

    # If no valid values in practical range, return small divisors (1, 2, 3, etc.)
    if not valid_m:
        valid_m = [
            m for m in range(1, min(dimension + 1, max_m + 1)) if dimension % m == 0
        ]

    return sorted(valid_m)


class ParameterSweeper:
    """
    Automated parameter sweep for FAISS indices.

    Systematically tests different configurations to build performance profiles.
    """

    def __init__(self, runner: BenchmarkRunner):
        """
        Initialize parameter sweeper.

        Parameters
        ----------
        runner : BenchmarkRunner
            Configured benchmark runner instance
        """
        self.runner = runner
        self.results = []

    def sweep_nprobe(
        self,
        index_type: str,
        vectors: np.ndarray,
        num_queries: int,
        k: int,
        nlist: int,
        nprobe_values: List[int],
        m: int = 16,
        nbits: int = 8,
        progress_callback: Optional[callable] = None,
    ) -> pd.DataFrame:
        """
        Sweep nprobe values to analyze recall vs latency tradeoff.

        IMPORTANT: Uses consistent train/test split across all nprobe values!

        Parameters
        ----------
        index_type : str
            "IVF" or "IVFPQ"
        vectors : np.ndarray
            Dataset vectors (will be split into database + queries)
        num_queries : int
            Number of queries per configuration
        k : int
            Number of neighbors to retrieve
        nlist : int
            Number of clusters (fixed)
        nprobe_values : List[int]
            List of nprobe values to test
        m : int, default=16
            Subvectors for IVFPQ
        nbits : int, default=8
            Bits for IVFPQ
        progress_callback : callable, optional
            Function to call with progress updates (current, total)

        Returns
        -------
        results_df : pd.DataFrame
            DataFrame with columns:
            - nprobe, recall, latency_mean, latency_p95, qps, memory_mb
        """
        from core.index_factory import build_index
        import faiss

        # Split data ONCE for all nprobe tests (critical for fair comparison!)
        database_vectors, query_vectors = self.runner.split_database_and_queries(
            vectors, num_queries
        )

        # Build ground truth ONCE
        d = database_vectors.shape[1]
        ground_truth_index = faiss.IndexFlatL2(d)
        ground_truth_index.add(database_vectors)

        # Build test index ONCE (we'll only change nprobe)
        test_index = build_index(index_type, database_vectors, nlist, m, nbits)

        results = []

        for idx, nprobe in enumerate(nprobe_values):
            if progress_callback:
                progress_callback(idx + 1, len(nprobe_values))

            # Only change nprobe parameter
            if index_type != "Flat":
                test_index.nprobe = nprobe

            # Run benchmark with same query set
            bench_results = self.runner.run_single_benchmark(
                index=test_index,
                query_vectors=query_vectors,
                k=k,
                ground_truth_index=ground_truth_index,
                compute_recall=True,
            )

            # Compute memory
            N, D = database_vectors.shape
            from .metrics import compute_memory_usage

            if index_type == "IVFPQ":
                memory_mb = compute_memory_usage("IVFPQ", N, D, m, nbits)
            else:
                memory_mb = compute_memory_usage(index_type, N, D)

            results.append(
                {
                    "nprobe": nprobe,
                    "recall": bench_results["recall"],
                    "latency_mean": bench_results["latency_stats"]["mean"],
                    "latency_p95": bench_results["latency_stats"]["p95"],
                    "latency_std": bench_results["latency_stats"]["std"],
                    "qps": bench_results["qps"],
                    "memory_mb": memory_mb,
                }
            )

        return pd.DataFrame(results)

    def sweep_m_values(
        self,
        vectors: np.ndarray,
        num_queries: int,
        k: int,
        nlist: int,
        nprobe: int,
        m_values: List[int],
        nbits: int = 8,
        progress_callback: Optional[callable] = None,
    ) -> pd.DataFrame:
        """
        Sweep PQ m values to analyze compression vs accuracy.

        IMPORTANT: m must divide vector dimension evenly!

        Parameters
        ----------
        vectors : np.ndarray
            Dataset vectors
        num_queries : int
            Number of queries per configuration
        k : int
            Number of neighbors to retrieve
        nlist : int
            Number of clusters
        nprobe : int
            Number of clusters to search
        m_values : List[int]
            List of m values to test (must divide dimension)
        nbits : int, default=8
            Bits per subvector (fixed)
        progress_callback : callable, optional
            Function to call with progress updates

        Returns
        -------
        results_df : pd.DataFrame
            DataFrame with sweep results
        """
        # Get dimension
        dimension = vectors.shape[1]

        # Filter out invalid m values (must divide dimension evenly)
        valid_m_values = [m for m in m_values if dimension % m == 0]
        invalid_m_values = [m for m in m_values if dimension % m != 0]

        if invalid_m_values:
            import warnings

            warnings.warn(
                f"Skipping invalid m values {invalid_m_values} - "
                f"dimension {dimension} is not divisible by these values. "
                f"Valid m values: {valid_m_values}"
            )

        if not valid_m_values:
            raise ValueError(
                f"No valid m values! Dimension is {dimension}. "
                f"m must be a divisor of {dimension}. "
                f"Try m values like: {get_valid_m_values(dimension)}"
            )

        results = []

        for idx, m in enumerate(valid_m_values):
            if progress_callback:
                progress_callback(idx + 1, len(valid_m_values))

            result = self.runner.run_benchmark(
                index_type="IVFPQ",
                vectors=vectors,
                num_queries=num_queries,
                k=k,
                nlist=nlist,
                nprobe=nprobe,
                m=m,
                nbits=nbits,
            )

            results.append(
                {
                    "m": m,
                    "recall": result["recall"],
                    "latency_mean": result["latency_mean"],
                    "latency_p95": result["latency_p95"],
                    "qps": result["qps"],
                    "memory_mb": result["memory_mb"],
                }
            )

        return pd.DataFrame(results)

    def sweep_nbits_values(
        self,
        vectors: np.ndarray,
        num_queries: int,
        k: int,
        nlist: int,
        nprobe: int,
        m: int,
        nbits_values: List[int],
        progress_callback: Optional[callable] = None,
    ) -> pd.DataFrame:
        """
        Sweep PQ nbits values to analyze precision vs memory.

        Parameters
        ----------
        vectors : np.ndarray
            Dataset vectors
        num_queries : int
            Number of queries per configuration
        k : int
            Number of neighbors to retrieve
        nlist : int
            Number of clusters
        nprobe : int
            Number of clusters to search
        m : int
            Number of subvectors (fixed)
        nbits_values : List[int]
            List of nbits values to test (e.g., [4, 6, 8])
        progress_callback : callable, optional
            Function to call with progress updates

        Returns
        -------
        results_df : pd.DataFrame
            DataFrame with sweep results
        """
        results = []

        for idx, nbits in enumerate(nbits_values):
            if progress_callback:
                progress_callback(idx + 1, len(nbits_values))

            result = self.runner.run_benchmark(
                index_type="IVFPQ",
                vectors=vectors,
                num_queries=num_queries,
                k=k,
                nlist=nlist,
                nprobe=nprobe,
                m=m,
                nbits=nbits,
            )

            results.append(
                {
                    "nbits": nbits,
                    "recall": result["recall"],
                    "latency_mean": result["latency_mean"],
                    "latency_p95": result["latency_p95"],
                    "qps": result["qps"],
                    "memory_mb": result["memory_mb"],
                }
            )

        return pd.DataFrame(results)

    def sweep_comprehensive(
        self,
        index_type: str,
        vectors: np.ndarray,
        num_queries: int,
        k: int,
        nlist_values: List[int],
        nprobe_values: List[int],
        m_values: Optional[List[int]] = None,
        nbits_values: Optional[List[int]] = None,
        progress_callback: Optional[callable] = None,
    ) -> pd.DataFrame:
        """
        Run comprehensive parameter sweep over multiple dimensions.

        Tests all combinations of specified parameters.

        Parameters
        ----------
        index_type : str
            "IVF" or "IVFPQ"
        vectors : np.ndarray
            Dataset vectors
        num_queries : int
            Number of queries per configuration
        k : int
            Number of neighbors to retrieve
        nlist_values : List[int]
            List of nlist values to test
        nprobe_values : List[int]
            List of nprobe values to test
        m_values : List[int], optional
            List of m values (for IVFPQ only)
        nbits_values : List[int], optional
            List of nbits values (for IVFPQ only)
        progress_callback : callable, optional
            Function to call with progress updates

        Returns
        -------
        results_df : pd.DataFrame
            DataFrame with all sweep results
        """
        results = []

        # Determine all configurations to test
        if index_type == "IVFPQ":
            m_values = m_values or [16]
            nbits_values = nbits_values or [8]

            configs = [
                (nlist, nprobe, m, nbits)
                for nlist in nlist_values
                for nprobe in nprobe_values
                for m in m_values
                for nbits in nbits_values
            ]
        else:
            configs = [
                (nlist, nprobe, None, None)
                for nlist in nlist_values
                for nprobe in nprobe_values
            ]

        total_configs = len(configs)

        for idx, config in enumerate(configs):
            nlist, nprobe, m, nbits = config

            if progress_callback:
                progress_callback(idx + 1, total_configs)

            # Skip invalid configurations
            if nprobe > nlist:
                continue

            result = self.runner.run_benchmark(
                index_type=index_type,
                vectors=vectors,
                num_queries=num_queries,
                k=k,
                nlist=nlist,
                nprobe=nprobe,
                m=m if index_type == "IVFPQ" else 16,
                nbits=nbits if index_type == "IVFPQ" else 8,
            )

            result_dict = {
                "index_type": index_type,
                "nlist": nlist,
                "nprobe": nprobe,
                "recall": result["recall"],
                "latency_mean": result["latency_mean"],
                "latency_p95": result["latency_p95"],
                "qps": result["qps"],
                "memory_mb": result["memory_mb"],
            }

            if index_type == "IVFPQ":
                result_dict["m"] = m
                result_dict["nbits"] = nbits

            results.append(result_dict)

        return pd.DataFrame(results)

    def find_optimal_config(
        self,
        results_df: pd.DataFrame,
        target_recall: float = 0.9,
        optimize_for: str = "latency",
    ) -> Dict[str, Any]:
        """
        Find optimal configuration from sweep results.

        Parameters
        ----------
        results_df : pd.DataFrame
            Results from parameter sweep
        target_recall : float, default=0.9
            Minimum acceptable recall
        optimize_for : str, default='latency'
            Metric to optimize: 'latency', 'qps', or 'memory'

        Returns
        -------
        optimal_config : Dict[str, Any]
            Configuration achieving best metric while meeting recall target
        """
        # Filter by recall threshold
        valid_configs = results_df[results_df["recall"] >= target_recall]

        if valid_configs.empty:
            return None

        # Find optimal based on metric
        if optimize_for == "latency":
            optimal_row = valid_configs.loc[valid_configs["latency_mean"].idxmin()]
        elif optimize_for == "qps":
            optimal_row = valid_configs.loc[valid_configs["qps"].idxmax()]
        elif optimize_for == "memory":
            optimal_row = valid_configs.loc[valid_configs["memory_mb"].idxmin()]
        else:
            raise ValueError(f"Unknown metric: {optimize_for}")

        return optimal_row.to_dict()
