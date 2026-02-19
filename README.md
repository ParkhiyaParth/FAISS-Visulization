# 🔬 FAISS Benchmarking Lab

A professional, production-grade benchmarking suite for Facebook AI Similarity Search (FAISS) with interactive visualizations and comprehensive performance analysis.

## 🎯 Features

### Core Capabilities

- **Multiple Index Types**
  - IndexFlatL2 (exact search baseline)
  - IndexIVFFlat (inverted file with flat encoding)
  - IndexIVFPQ (inverted file with product quantization)

- **Two Operation Modes**
  - **Single Query Mode**: Interactive exploration with real-time visualizations
  - **Benchmark Mode**: Systematic performance testing with statistical analysis

- **Dual Dataset Support**
  - **Text Embeddings**: SentenceTransformer-based semantic search
  - **Synthetic Vectors**: Deterministic clustered datasets for reproducible experiments

### 🚀 Benchmark Mode Features

#### 1. Automatic Query Benchmarking

- Sample N queries from dataset
- Compare against ground truth (Flat index)
- Compute comprehensive metrics:
  - **Latency**: Mean, P95, P99, Std Dev
  - **Recall@K**: Accuracy measurement
  - **QPS**: Queries per second throughput
  - **Memory**: Index size estimation

#### 2. Parameter Sweep Capability

Systematically test multiple configurations:

- **nprobe values**: Search accuracy vs speed tradeoff
- **m values**: Product Quantization subvectors (compression control)
- **nbits values**: Bits per subvector (precision control)

For each configuration:

- Automatic benchmark execution
- Results stored in pandas DataFrame
- CSV export for external analysis

#### 3. Professional Visualizations

Built with Plotly for publication-quality plots:

- **Recall vs nprobe**: Shows accuracy improvement curve
- **Latency vs nprobe**: Shows computational cost
- **Recall vs Latency Tradeoff**: Pareto frontier analysis
- **Memory vs Recall**: Compression-accuracy tradeoff
- **Latency Distribution**: Histogram with percentile markers
- **QPS Comparison**: Throughput across configurations

#### 4. Synthetic Dataset Generator

```python
generate_clustered_dataset(
    num_clusters=10,
    samples_per_cluster=100,
    dimension=128,
    separation_strength=3.0,
    random_seed=42
)
```

Generates realistic clustered data with:

- Controlled cluster separation
- Deterministic reproducibility
- No dependency on text embeddings
- Adjustable dimensionality (64-768)

#### 5. Clean Architecture

```
benchmark/
    __init__.py          # Package interface
    runner.py            # Core benchmark execution
    sweeper.py           # Parameter sweep automation
    metrics.py           # Statistical metrics computation
    plots.py             # Plotly visualization library
    dataset_generator.py # Synthetic data generation
```

Separation of concerns:

- Business logic isolated from UI
- Reusable components
- Easy to extend and test

#### 6. Deterministic Reproducibility

- Random seed control for all operations
- Ground truth index caching (avoid rebuilds)
- Consistent query sampling
- Reproducible parameter sweeps

## 📁 Project Structure

```
FAISS-Visulization/
│
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
│
├── core/                     # Core FAISS functionality
│   ├── embeddings.py         # SentenceTransformer interface
│   ├── index_factory.py      # FAISS index builders
│   ├── search.py             # Search execution
│   ├── metrics.py            # Basic recall computation
│   └── memory.py             # Memory estimation
│
├── visualization/            # Single query visualizations
│   ├── projection.py         # PCA dimension reduction
│   └── plots.py              # 2D scatter plots
│
└── benchmark/                # Professional benchmarking suite
    ├── __init__.py
    ├── runner.py             # Benchmark execution engine
    ├── sweeper.py            # Parameter sweep automation
    ├── metrics.py            # Advanced metrics (P95, QPS, etc.)
    ├── plots.py              # Benchmark visualizations
    └── dataset_generator.py  # Synthetic data generation
```

## 🚀 Quick Start

### Installation

```bash
# Clone or navigate to the project directory
cd "FAISS Visulization"

# Install dependencies
pip install -r requirements.txt

# Run the application
streamlit run app.py
```

### Usage

#### Single Query Mode

1. Select **"Single Query Mode"** in the sidebar
2. Choose dataset type:
   - **Text Embeddings**: Enter sentences for semantic search
   - **Synthetic Vectors**: Configure clustered dataset parameters
3. Configure index settings (nlist, nprobe, m, nbits)
4. Click **"Build Index"**
5. Enter a query or generate random query
6. View results with 2D visualization

#### Benchmark Mode

1. Select **"Benchmark Mode"** in the sidebar
2. Configure and build your index
3. Set number of test queries (10-10,000)
4. Choose benchmark type:

**Single Configuration:**

- Tests current index settings
- Provides detailed latency distribution
- Shows P95, P99 percentiles

**Parameter Sweep:**

- Select parameter to sweep (nprobe, m, or nbits)
- Define range/values to test
- Run automated sweep
- View comparison plots
- Export results to CSV
- Find optimal configuration for target recall

## 📊 Benchmark Metrics Explained

### Latency Metrics

- **Mean**: Average query time
- **P95**: 95% of queries complete faster than this
- **P99**: 99% of queries complete faster than this (tail latency)
- **Std Dev**: Latency variance/consistency

### Recall@K

Fraction of true nearest neighbors found:

- `1.0` (100%): Perfect accuracy
- `0.9` (90%): Misses 10% of true neighbors
- Higher is better

### QPS (Queries Per Second)

Throughput metric:

- Higher = faster index
- Inverse of mean latency
- Important for production systems

### Memory Usage

Approximate index size in MB:

- **Flat**: N × D × 4 bytes
- **IVFPQ**: N × m × (nbits/8) bytes

## 🎓 Use Cases

### 1. Research & Development

- Compare FAISS index types systematically
- Generate figures for papers/reports
- Reproduce experiments with deterministic seeds

### 2. Production Optimization

- Find optimal nprobe for your recall requirements
- Balance latency, memory, and accuracy
- Understand P95/P99 for SLA planning

### 3. Education

- Learn how FAISS parameters affect performance
- Visualize accuracy-speed tradeoffs
- Experiment with synthetic datasets

### 4. Capacity Planning

- Estimate memory requirements
- Project QPS for production workloads
- Understand scaling characteristics

## ⚙️ Index Parameters Guide

### nlist (Number of Clusters)

- **What**: Partitions dataset into clusters
- **Typical**: 10-200 (use √N as starting point)
- **Impact**: More clusters = better partitioning but higher overhead

### nprobe (Clusters to Search)

- **What**: How many clusters to check during search
- **Typical**: 1-100
- **Impact**: Higher nprobe = better recall but slower search
- **Tip**: Use parameter sweep to find sweet spot

### m (PQ Subvectors)

- **What**: Split vectors into m parts for compression
- **Typical**: 8, 16, 24, 32
- **Impact**: Higher m = better quality but more memory
- **Constraint**: Must divide vector dimension

### nbits (PQ Bits)

- **What**: Bits per subvector centroid
- **Typical**: 4, 6, 8
- **Impact**: More bits = higher precision but more memory
- **Memory**: Each vector uses m × (nbits/8) bytes

## 🔧 Advanced Features

### Ground Truth Caching

The runner caches the Flat index to avoid rebuilding:

```python
runner.set_ground_truth(vectors)  # Called once
# Subsequent benchmarks reuse this index
```

### Reproducible Experiments

Control randomness:

```python
random_seed = 42  # Set in UI
runner = BenchmarkRunner(random_seed=42)
```

### CSV Export

Export any sweep results:

```python
sweep_results.to_csv('results.csv')
```

### Optimal Configuration Finder

```python
optimal = sweeper.find_optimal_config(
    results_df,
    target_recall=0.90,
    optimize_for='latency'  # or 'qps', 'memory'
)
```

## 📈 Performance Tips

1. **Start Small**: Test with 100 queries, then scale up
2. **Cache Ground Truth**: Don't rebuild Flat index unnecessarily
3. **Use Synthetic Data**: Much faster than embedding text
4. **Sweep Smartly**: Test nprobe first (fastest parameter)
5. **Target 90-95% Recall**: Sweet spot for most applications

## 🐛 Troubleshooting

### "Not enough vectors for IVFPQ"

- Reduce m or nbits
- Increase dataset size
- App will auto-adjust parameters

### "Memory error"

- Use IVFPQ instead of IVF
- Reduce m or nbits
- Use smaller dataset for testing

### Slow parameter sweeps

- Reduce num_queries
- Test fewer parameter values
- Use synthetic data instead of embeddings

## 📚 References

- [FAISS GitHub](https://github.com/facebookresearch/faiss)
- [FAISS Documentation](https://faiss.ai/)
- [Product Quantization Paper](https://inria.hal.science/inria-00514462/)

## 🤝 Contributing

This is a production-ready benchmarking lab. To extend:

1. Add new index types in `core/index_factory.py`
2. Add new metrics in `benchmark/metrics.py`
3. Add new plots in `benchmark/plots.py`
4. Add new sweep types in `benchmark/sweeper.py`

## 📝 License

Built for ML infrastructure teams and researchers.

---

**Built with**: Streamlit • FAISS • Plotly • SentenceTransformers • NumPy • Pandas • scikit-learn
