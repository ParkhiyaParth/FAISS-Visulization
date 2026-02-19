import streamlit as st
import numpy as np
import pandas as pd
from core.embeddings import embed
from core.index_factory import build_index
from core.search import run_search
from core.metrics import recall_at_k
from core.memory import flat_memory_mb, pq_memory_mb
from visualization.projection import reduce_to_2d
from visualization.plots import plot_vectors, add_query_and_neighbors
from benchmark.runner import BenchmarkRunner
from benchmark.sweeper import ParameterSweeper, get_valid_m_values
from benchmark.dataset_generator import (
    generate_clustered_dataset,
    generate_random_dataset,
)
from benchmark.plots import (
    plot_recall_vs_nprobe,
    plot_latency_vs_nprobe,
    plot_recall_vs_latency,
    plot_memory_vs_recall,
    plot_qps_comparison,
    plot_latency_distribution,
    create_results_table,
)

st.set_page_config(layout="wide")
st.title("🔬 FAISS Benchmarking Lab")

# ---------------- Sidebar Controls ----------------
st.sidebar.header("⚙️ Mode Selection")

# Mode toggle - main feature of the upgrade
app_mode = st.sidebar.radio(
    "Select Mode",
    ["Single Query Mode", "Benchmark Mode"],
    help="""
    **Single Query Mode**: Interactive exploration with visualizations
    **Benchmark Mode**: Professional benchmarking with parameter sweeps
    """,
)

st.sidebar.markdown("---")
st.sidebar.header("Index Settings")

index_type = st.sidebar.selectbox("Index Type", ["Flat", "IVF", "IVFPQ"])

# Initialize default values
nlist = 50
nprobe = 10
m = 16
nbits = 8

# Show only relevant parameters based on index type
if index_type in ["IVF", "IVFPQ"]:
    nlist = st.sidebar.slider(
        "nlist",
        10,
        200,
        50,
        help="""
Number of clusters (inverted lists).

Higher nlist:
- More clusters
- More precise grouping
- Requires more training
- Better accuracy (if dataset is large)

Too small → clusters too broad.
Too large → overhead increases.
""",
    )

    nprobe = st.sidebar.slider(
        "nprobe",
        1,
        100,
        10,
        help="""
Number of clusters searched during query.

Low nprobe:
- Faster search
- Lower recall (may miss results)

High nprobe:
- Slower search
- Higher recall

Think of it as:
'How many buckets should FAISS look into?'
""",
    )

if index_type == "IVFPQ":
    # Provide smart default for m (optimal for 384D vectors)
    # Will be validated against actual dimension when building index
    optimal_m_default = 16  # Good for 256-512D vectors

    m = st.sidebar.slider(
        "m (PQ subvectors)",
        4,
        64,
        optimal_m_default,
        help="""
Number of sub-vectors for Product Quantization.

⚠️ IMPORTANT: Each subvector should be 16-64D
- Too high m → poor recall (< 0.7)
- Optimal m → good recall (> 0.85)

Rule of thumb: m ≈ dimension / 24

Higher m:
- Stronger compression
- LOWER accuracy (more quantization error)

Lower m:
- Less compression
- HIGHER accuracy

Example: For 384D vectors, m=12-16 is optimal
""",
    )

    # Show general guidance about m selection
    st.sidebar.info(
        f"💡 **m Selection Guide:**\n\n"
        f"- 128D → m=8 (16D subs)\n"
        f"- 384D → m=12-16 (24-32D subs)\n"
        f"- 768D → m=16-24 (32-48D subs)\n\n"
        f"Your m={m} will be validated when building index."
    )

    nbits = st.sidebar.slider(
        "nbits",
        4,
        12,
        8,
        help="""
Bits per subvector centroid.

nbits=8 → 256 centroids (standard)
nbits=10 → 1024 centroids (better quality)
nbits=12 → 4096 centroids (highest quality)

Higher nbits:
- More centroids per subvector
- Better precision
- More memory

Lower nbits:
- Stronger compression
- Lower recall
""",
    )

k = st.sidebar.slider(
    "Top-K",
    1,
    20,
    5,
    help="""
Number of nearest neighbors returned.

Higher K:
- More results shown
- Slightly slower search

Does NOT affect index quality.
Only affects how many matches you retrieve.
""",
)


# ---------------- Data Input ----------------
st.header("📊 Dataset Configuration")

# Dataset type selection
dataset_type = st.radio(
    "Dataset Type",
    ["Text Embeddings", "Synthetic Vectors"],
    horizontal=True,
    help="""
    **Text Embeddings**: Use SentenceTransformer to embed text data
    **Synthetic Vectors**: Generate clustered numeric vectors (faster, deterministic)
    """,
)

# Initialize session state for random seed
if "random_seed" not in st.session_state:
    st.session_state["random_seed"] = 42

if dataset_type == "Text Embeddings":
    dataset_input = st.text_area("Enter sentences (one per line)")
    use_synthetic = False
else:
    use_synthetic = True
    dataset_input = None

    col1, col2, col3 = st.columns(3)
    with col1:
        num_clusters = st.number_input(
            "Number of Clusters",
            5,
            100,
            10,
            help="Number of distinct clusters in the dataset",
        )
    with col2:
        samples_per_cluster = st.number_input(
            "Samples per Cluster", 10, 1000, 100, help="Vectors per cluster"
        )
    with col3:
        dimension = st.selectbox(
            "Dimension",
            [64, 128, 256, 384, 512, 768],
            index=1,
            help="Vector dimensionality",
        )

    col4, col5 = st.columns(2)
    with col4:
        separation_strength = st.slider(
            "Cluster Separation",
            1.0,
            10.0,
            3.0,
            0.5,
            help="Higher = more separated clusters",
        )
    with col5:
        random_seed = st.number_input(
            "Random Seed", 0, 10000, 42, help="For reproducible experiments"
        )
        st.session_state["random_seed"] = random_seed

    total_samples = num_clusters * samples_per_cluster
    st.info(f"📈 Total vectors: **{total_samples:,}** × **{dimension}** dimensions")

if st.button("Build Index"):
    with st.spinner("Building index..."):
        # Generate or embed vectors
        if use_synthetic:
            vectors, labels = generate_clustered_dataset(
                num_clusters=num_clusters,
                samples_per_cluster=samples_per_cluster,
                dimension=dimension,
                separation_strength=separation_strength,
                random_seed=st.session_state["random_seed"],
            )
            sentences = [
                f"Vector {i} (Cluster {labels[i]})" for i in range(len(vectors))
            ]
        elif dataset_input:
            sentences = [s.strip() for s in dataset_input.split("\n") if s.strip()]
            vectors = embed(sentences)
        else:
            st.warning("⚠️ Please provide dataset input")
            st.stop()

        num_vectors = vectors.shape[0]
        adjusted_nlist = nlist
        adjusted_m = m
        adjusted_nbits = nbits
        warnings = []

        # Validate parameters based on number of vectors
        if index_type != "Flat":
            # nlist must be <= num_vectors
            if adjusted_nlist > num_vectors:
                adjusted_nlist = num_vectors
                warnings.append(f"nlist: {nlist} → {adjusted_nlist}")

        if index_type == "IVFPQ":
            # Validate m divides dimension evenly
            vector_dimension = vectors.shape[1]
            if vector_dimension % adjusted_m != 0:
                # Find nearest valid m value
                valid_m_values = get_valid_m_values(vector_dimension)
                if valid_m_values:
                    # Find closest valid m
                    adjusted_m = min(valid_m_values, key=lambda x: abs(x - adjusted_m))
                    warnings.append(
                        f"m: {m} → {adjusted_m} (dimension {vector_dimension} must be divisible by m)"
                    )
                else:
                    st.error(
                        f"❌ No valid m values found for dimension {vector_dimension}"
                    )
                    st.stop()

            # Warn about PQ quality based on subvector dimension
            subvector_dim = vector_dimension / adjusted_m
            if subvector_dim < 16:
                st.warning(
                    f"⚠️ **PQ Quality Warning**: m={adjusted_m} creates {subvector_dim:.0f}D subvectors.\n\n"
                    f"**Expected Impact:**\n"
                    f"- Recall will likely be **< 0.70** even with high nprobe\n"
                    f"- PQ quantization error will dominate\n\n"
                    f"**Recommendation:** Reduce m to ≤ {vector_dimension // 16} for better recall.\n\n"
                    f"See **RECALL_PLATEAU_DIAGNOSIS.md** for detailed explanation."
                )

            # Product Quantization needs: num_vectors >= 2^nbits * m (minimum)
            min_vectors_needed = (2**adjusted_nbits) * adjusted_m

            if num_vectors < min_vectors_needed:
                # Reduce m and nbits to fit available vectors
                if adjusted_nbits > 4:
                    adjusted_nbits = 4
                    warnings.append(
                        f"nbits: {nbits} → {adjusted_nbits} (not enough vectors)"
                    )

                if num_vectors < (2**adjusted_nbits) * adjusted_m:
                    adjusted_m = max(1, num_vectors // (2**adjusted_nbits))
                    warnings.append(f"m: {m} → {adjusted_m} (not enough vectors)")

            # Check if training data is sufficient for good PQ quality
            recommended_training_size = adjusted_m * (2**adjusted_nbits) * 30
            if num_vectors < recommended_training_size:
                st.info(
                    f"ℹ️ **Training Data Notice**: For optimal PQ quality with m={adjusted_m}, nbits={adjusted_nbits}:\n\n"
                    f"- Current vectors: **{num_vectors:,}**\n"
                    f"- Recommended: **{recommended_training_size:,}+** vectors\n\n"
                    f"Training with fewer vectors may reduce recall quality."
                )

        if warnings:
            st.warning(
                "⚠️ Adjusted parameters for dataset size:\n• " + "\n• ".join(warnings)
            )

        index = build_index(
            index_type, vectors, adjusted_nlist, adjusted_m, adjusted_nbits
        )

        # Extract cluster IDs for IVF indices
        if index_type != "Flat":
            _, cluster_ids = index.quantizer.search(vectors, 1)
            cluster_ids = cluster_ids.flatten()
        else:
            cluster_ids = None

        st.session_state["cluster_ids"] = cluster_ids

        if index_type != "Flat":
            index.nprobe = nprobe

        st.session_state["index"] = index
        st.session_state["vectors"] = vectors
        st.session_state["sentences"] = sentences
        st.session_state["use_synthetic"] = use_synthetic
        st.session_state["adjusted_nlist"] = adjusted_nlist
        st.session_state["adjusted_m"] = adjusted_m
        st.session_state["adjusted_nbits"] = adjusted_nbits

        st.success(f"✅ Index built successfully! ({num_vectors:,} vectors)")

# ============================================================================
# SINGLE QUERY MODE
# ============================================================================
if app_mode == "Single Query Mode":
    # st.markdown("---")
    # st.header("🔍 Single Query Search")

    st.markdown("---")
    st.header("🔍 Single Query Search")

    if "index" not in st.session_state:
        st.info("👆 Please build an index first")
        st.stop()

    # Query input based on dataset type
    if st.session_state.get("use_synthetic", False):
        st.write("**Search with random query vector**")
        if st.button("Generate & Search Random Query"):
            query_vec = np.random.randn(1, st.session_state["vectors"].shape[1]).astype(
                np.float32
            )
            query = "Random Query Vector"
        else:
            st.stop()
    else:
        query = st.text_input("Enter query")
        if not query:
            st.stop()
        query_vec = embed([query])

    if st.button("Search") or (
        st.session_state.get("use_synthetic", False) and query_vec is not None
    ):

        # Ground truth using Flat
        from core.index_factory import build_index

        flat_index = build_index("Flat", st.session_state["vectors"])
        D_true, I_true, _ = run_search(flat_index, query_vec, k)

        # Selected index
        D_test, I_test, latency = run_search(st.session_state["index"], query_vec, k)

        recall = recall_at_k(I_true, I_test)

        # Display metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Search Time", f"{latency*1000:.2f} ms")
        with col2:
            st.metric(f"Recall@{k}", f"{recall:.2%}")
        with col3:
            qps = 1.0 / latency if latency > 0 else 0
            st.metric("QPS", f"{qps:.1f}")

        results = [st.session_state["sentences"][i] for i in I_test[0]]

        st.subheader("📝 Results")
        for idx, r in enumerate(results, 1):
            st.write(f"{idx}. {r}")

        # Build distance array for all vectors
        retrieved_ids = I_test[0]
        distances = np.zeros(len(st.session_state["sentences"]))
        for idx, dist in zip(I_test[0], D_test[0]):
            distances[idx] = dist

        # Visualization (only if we have enough samples for PCA)
        num_vectors = st.session_state["vectors"].shape[0]
        if num_vectors >= 2:
            st.subheader("📊 Vector Space Visualization")
            reduced_vectors, pca = reduce_to_2d(st.session_state["vectors"])
            fig = plot_vectors(
                reduced_vectors,
                st.session_state["sentences"],
                cluster_ids=st.session_state.get("cluster_ids"),
                distances=distances,
                retrieved_ids=retrieved_ids,
            )

            reduced_query = pca.transform(query_vec)
            reduced_neighbors = reduced_vectors[I_test[0]]

            fig = add_query_and_neighbors(fig, reduced_query[0], reduced_neighbors)

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(
                "ℹ️ Visualization requires at least 2 vectors in the dataset. Please add more data."
            )

        # Memory
        N, D = st.session_state["vectors"].shape

        st.subheader("💾 Memory Usage")

        if index_type == "IVFPQ":
            mem = pq_memory_mb(
                N, st.session_state["adjusted_m"], st.session_state["adjusted_nbits"]
            )
        else:
            mem = flat_memory_mb(N, D)

        st.write(f"Approx Memory: **{mem:.2f} MB**")

# ============================================================================
# BENCHMARK MODE
# ============================================================================
elif app_mode == "Benchmark Mode":
    st.markdown("---")
    st.header("🚀 Benchmark Dashboard")

    if "index" not in st.session_state:
        st.info("👆 Please build an index first")
        st.stop()

    # Benchmark configuration
    st.subheader("⚙️ Benchmark Configuration")

    col1, col2 = st.columns(2)
    with col1:
        num_queries = st.number_input(
            "Number of Test Queries",
            min_value=10,
            max_value=10000,
            value=100,
            step=10,
            help="More queries = more accurate statistics, but slower",
        )
    with col2:
        benchmark_type = st.selectbox(
            "Benchmark Type",
            ["Single Configuration", "Parameter Sweep"],
            help="""
            **Single Configuration**: Test current settings
            **Parameter Sweep**: Test multiple configurations automatically
            """,
        )

    # Initialize benchmark runner
    if "benchmark_runner" not in st.session_state:
        st.session_state["benchmark_runner"] = BenchmarkRunner(
            random_seed=st.session_state.get("random_seed", 42)
        )

    runner = st.session_state["benchmark_runner"]

    # Set ground truth (cache it for performance)
    if "ground_truth_set" not in st.session_state or st.session_state[
        "ground_truth_set"
    ] != id(st.session_state["vectors"]):
        with st.spinner("Building ground truth index..."):
            runner.set_ground_truth(st.session_state["vectors"])
            st.session_state["ground_truth_set"] = id(st.session_state["vectors"])

    # ========================================================================
    # SINGLE CONFIGURATION BENCHMARK
    # ========================================================================
    if benchmark_type == "Single Configuration":
        st.markdown("---")

        # Validate dataset size for benchmarking
        total_vectors = st.session_state["vectors"].shape[0]
        database_size = total_vectors - num_queries

        # Show dataset split preview
        st.info(
            f"📊 **Dataset Split Preview:**\n\n"
            f"- Total vectors: **{total_vectors:,}**\n"
            f"- Database (for index): **{database_size:,}** vectors\n"
            f"- Queries (for testing): **{num_queries:,}** vectors\n\n"
            f"The benchmark will build a NEW index using only the database vectors."
        )

        # Validate sufficient data
        warnings = []

        if index_type != "Flat":
            # Check nlist vs database size
            current_nlist = st.session_state.get("adjusted_nlist", nlist)
            if current_nlist >= database_size:
                warnings.append(
                    f"⚠️ nlist ({current_nlist}) >= database size ({database_size:,}). "
                    f"Recommend: nlist ≤ {database_size // 2}"
                )

        if index_type == "IVFPQ":
            current_m = st.session_state.get("adjusted_m", m)
            current_nbits = st.session_state.get("adjusted_nbits", nbits)
            min_recommended = current_m * (2**current_nbits) * 30

            if database_size < min_recommended:
                warnings.append(
                    f"⚠️ Database size ({database_size:,}) < recommended ({min_recommended:,}) for m={current_m}, nbits={current_nbits}. "
                    f"This will cause poor recall! Consider: reduce queries, increase dataset, or reduce m."
                )

        if warnings:
            st.error("**⚠️ VALIDATION WARNINGS:**\n\n" + "\n\n".join(warnings))
            st.warning(
                "These issues will likely cause very low recall (< 10%). Fix before benchmarking!"
            )

        if st.button("🚀 Run Benchmark", type="primary"):
            with st.spinner(f"Running benchmark with {num_queries} queries..."):
                results = runner.run_benchmark(
                    index_type=index_type,
                    vectors=st.session_state["vectors"],
                    num_queries=num_queries,
                    k=k,
                    nlist=st.session_state.get("adjusted_nlist", nlist),
                    nprobe=nprobe,
                    m=st.session_state.get("adjusted_m", m),
                    nbits=st.session_state.get("adjusted_nbits", nbits),
                )

                st.session_state["benchmark_results"] = results
                st.success("✅ Benchmark completed!")

        # Display results
        if "benchmark_results" in st.session_state:
            results = st.session_state["benchmark_results"]

            st.markdown("### 📊 Benchmark Results")

            # Key metrics in columns
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("Recall@K", f"{results['recall']:.2%}")
            with col2:
                st.metric("Mean Latency", f"{results['latency_mean']*1000:.2f} ms")
            with col3:
                st.metric("P95 Latency", f"{results['latency_p95']*1000:.2f} ms")
            with col4:
                st.metric("QPS", f"{results['qps']:.1f}")
            with col5:
                st.metric("Memory", f"{results['memory_mb']:.1f} MB")

            # Diagnose low recall
            if results["recall"] < 0.10:
                st.error(
                    f"🔴 **CRITICAL: Extremely Low Recall ({results['recall']:.2%})**\n\n"
                    f"**Likely Causes:**\n"
                    f"1. **Insufficient training data** → Database has too few vectors for IVFPQ\n"
                    f"2. **nlist too high** → More clusters than vectors\n"
                    f"3. **PQ requires more data** → m×2^nbits×30 vectors needed\n\n"
                    f"**Quick Fix:**\n"
                    f"- Increase total dataset size to 5,000+ vectors\n"
                    f"- OR reduce num_queries to keep more vectors in database\n"
                    f"- OR use IndexIVFFlat instead of IVFPQ\n\n"
                    f"Check configuration details in 'Detailed Statistics' below."
                )
            elif results["recall"] < 0.70 and index_type == "IVFPQ":
                st.warning(
                    f"⚠️ **Low Recall ({results['recall']:.2%})** - Likely due to aggressive PQ compression (high m value).\n\n"
                    f"See RECALL_PLATEAU_DIAGNOSIS.md for details."
                )

            # Latency distribution
            st.markdown("### 📈 Latency Distribution")
            fig_dist = plot_latency_distribution(results["latencies"])
            st.plotly_chart(fig_dist, use_container_width=True)

            # Detailed statistics
            with st.expander("📋 Detailed Statistics"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Configuration:**")
                    for key, value in results["config"].items():
                        if value is not None:
                            st.write(f"- {key}: {value}")
                with col2:
                    st.write("**Latency Stats:**")
                    st.write(f"- Min: {results['latency_mean']*1000:.3f} ms")
                    st.write(f"- Mean: {results['latency_mean']*1000:.3f} ms")
                    st.write(f"- Std: {results['latency_std']*1000:.3f} ms")
                    st.write(f"- P95: {results['latency_p95']*1000:.3f} ms")
                    st.write(f"- P99: {results['latency_p99']*1000:.3f} ms")

    # ========================================================================
    # PARAMETER SWEEP
    # ========================================================================
    else:
        st.markdown("---")
        st.subheader("🔧 Sweep Configuration")

        # Initialize sweeper
        if "sweeper" not in st.session_state:
            st.session_state["sweeper"] = ParameterSweeper(runner)

        sweeper = st.session_state["sweeper"]

        # Sweep parameter selection
        sweep_param = st.selectbox(
            "Parameter to Sweep",
            ["nprobe", "m (PQ subvectors)", "nbits (PQ bits)"],
            help="Select which parameter to vary systematically",
        )

        if sweep_param == "nprobe":
            col1, col2, col3 = st.columns(3)
            with col1:
                nprobe_min = st.number_input("Min nprobe", 1, 100, 1)
            with col2:
                nprobe_max = st.number_input(
                    "Max nprobe",
                    1,
                    200,
                    min(50, st.session_state.get("adjusted_nlist", 50)),
                )
            with col3:
                nprobe_step = st.number_input("Step", 1, 20, 5)

            nprobe_values = list(range(nprobe_min, nprobe_max + 1, nprobe_step))
            st.info(f"Will test {len(nprobe_values)} configurations: {nprobe_values}")

        elif sweep_param == "m (PQ subvectors)":
            if index_type != "IVFPQ":
                st.warning("⚠️ PQ sweep only works with IVFPQ index type")
                st.stop()

            # Get valid m values for current dimension
            dimension = st.session_state["vectors"].shape[1]
            valid_m_options = get_valid_m_values(dimension, max_m=64)

            if not valid_m_options:
                st.error(
                    f"❌ Cannot perform m sweep: dimension {dimension} has no valid m values in range 4-64. "
                    f"m must divide {dimension} evenly."
                )
                st.stop()

            # Show info about dimension constraint
            st.info(
                f"📐 Vector dimension: {dimension}. "
                f"Valid m values (must divide {dimension}): {valid_m_options}"
            )

            # Select default values smartly
            if len(valid_m_options) >= 3:
                default_m = valid_m_options[
                    len(valid_m_options) // 4 : len(valid_m_options) // 4 + 3
                ]
            else:
                default_m = valid_m_options[: min(2, len(valid_m_options))]

            m_values = st.multiselect(
                "m values to test",
                valid_m_options,
                default=default_m,
                help=f"Only showing values that divide dimension {dimension} evenly",
            )

            if not m_values:
                st.warning("⚠️ Please select at least one m value to test")
                st.stop()

        else:  # nbits
            if index_type != "IVFPQ":
                st.warning("⚠️ PQ sweep only works with IVFPQ index type")
                st.stop()
            nbits_values = st.multiselect(
                "nbits values to test", [4, 6, 8], default=[4, 8]
            )

        # Run sweep
        if st.button("🚀 Run Parameter Sweep", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()

            def update_progress(current, total):
                progress = current / total
                progress_bar.progress(progress)
                status_text.text(f"Testing configuration {current}/{total}...")

            with st.spinner("Running parameter sweep..."):
                if sweep_param == "nprobe":
                    sweep_results = sweeper.sweep_nprobe(
                        index_type=index_type,
                        vectors=st.session_state["vectors"],
                        num_queries=num_queries,
                        k=k,
                        nlist=st.session_state.get("adjusted_nlist", nlist),
                        nprobe_values=nprobe_values,
                        m=st.session_state.get("adjusted_m", m),
                        nbits=st.session_state.get("adjusted_nbits", nbits),
                        progress_callback=update_progress,
                    )
                elif sweep_param == "m (PQ subvectors)":
                    sweep_results = sweeper.sweep_m_values(
                        vectors=st.session_state["vectors"],
                        num_queries=num_queries,
                        k=k,
                        nlist=st.session_state.get("adjusted_nlist", nlist),
                        nprobe=nprobe,
                        m_values=m_values,
                        nbits=st.session_state.get("adjusted_nbits", nbits),
                        progress_callback=update_progress,
                    )
                else:
                    sweep_results = sweeper.sweep_nbits_values(
                        vectors=st.session_state["vectors"],
                        num_queries=num_queries,
                        k=k,
                        nlist=st.session_state.get("adjusted_nlist", nlist),
                        nprobe=nprobe,
                        m=st.session_state.get("adjusted_m", m),
                        nbits_values=nbits_values,
                        progress_callback=update_progress,
                    )

                st.session_state["sweep_results"] = sweep_results
                st.session_state["sweep_param"] = sweep_param
                progress_bar.progress(1.0)
                status_text.text("✅ Sweep completed!")

        # Display sweep results
        if "sweep_results" in st.session_state:
            sweep_results = st.session_state["sweep_results"]
            sweep_param = st.session_state["sweep_param"]

            st.markdown("---")
            st.markdown("### 📊 Sweep Results")

            # Results table
            st.markdown("#### 📋 Results Table")
            display_df = create_results_table(sweep_results)
            st.dataframe(display_df, use_container_width=True)

            # CSV export
            csv = sweep_results.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name=f"faiss_sweep_{sweep_param}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )

            # Visualizations
            st.markdown("#### 📈 Visualizations")

            if sweep_param == "nprobe":
                col1, col2 = st.columns(2)
                with col1:
                    fig1 = plot_recall_vs_nprobe(sweep_results)
                    st.plotly_chart(fig1, use_container_width=True)
                with col2:
                    fig2 = plot_latency_vs_nprobe(sweep_results)
                    st.plotly_chart(fig2, use_container_width=True)

                # Tradeoff curve
                fig3 = plot_recall_vs_latency(sweep_results, color_by="nprobe")
                st.plotly_chart(fig3, use_container_width=True)

            else:
                # For m or nbits sweeps
                fig1 = plot_recall_vs_latency(sweep_results)
                st.plotly_chart(fig1, use_container_width=True)

                col1, col2 = st.columns(2)
                with col1:
                    fig2 = plot_memory_vs_recall(sweep_results)
                    st.plotly_chart(fig2, use_container_width=True)
                with col2:
                    fig3 = plot_qps_comparison(sweep_results)
                    st.plotly_chart(fig3, use_container_width=True)

            # Find optimal configuration
            with st.expander("🎯 Find Optimal Configuration"):
                col1, col2 = st.columns(2)
                with col1:
                    target_recall = st.slider("Target Recall", 0.5, 1.0, 0.9, 0.05)
                with col2:
                    optimize_for = st.selectbox(
                        "Optimize For", ["latency", "qps", "memory"]
                    )

                optimal = sweeper.find_optimal_config(
                    sweep_results,
                    target_recall=target_recall,
                    optimize_for=optimize_for,
                )

                if optimal:
                    st.success("✅ Optimal configuration found!")
                    st.json(optimal)
                else:
                    st.warning(
                        f"⚠️ No configuration found with recall >= {target_recall:.1%}"
                    )
