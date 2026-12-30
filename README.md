# VectorForge

A vector search engine implemented from scratch in Python and NumPy, developed as part of the ACM Student Chapter, IIT Roorkee project.

VectorForge supports exact nearest-neighbour search and two approximate nearest-neighbour algorithms, IVF-Flat and Hierarchical Navigable Small World (HNSW). It also includes a semantic search application for retrieving scientific papers using pretrained sentence embeddings.

The project explores how different indexing strategies affect retrieval accuracy, query latency, construction time and memory consumption. All similarity calculations, clustering algorithms, index construction and retrieval mechanisms are implemented independently.

[Design Document](DESIGN.md) · [Benchmark Results](results/) · [Demo Video](DEMO_VIDEO_URL)

## Overview

Exhaustive nearest-neighbour search requires comparing a query against every vector in the database. For N vectors of dimension D, this requires O(ND) computation per query.

The motivation behind this project was to investigate how much of that computation could be avoided while retaining most of the nearest neighbours. I implemented two approaches to this problem. IVF-Flat partitions the vector space using k-means clustering, while HNSW constructs a hierarchy of proximity graphs.

Both implementations share the same underlying vector store and are evaluated against a vectorized exhaustive search baseline.

<p align="center">
  <img
    src="assets/architecture.svg"
    alt="VectorForge system architecture"
    width="900"
  >
</p>

<p align="center">
  <em>Figure 1. High-level architecture of VectorForge.</em>
</p>

## Features

- Configurable vector dimensions, unique integer identifiers and bulk insertion.
- Euclidean distance, cosine similarity and dot product.
- Exact Top-K retrieval with deterministic tie-breaking.
- IVF-Flat with batched Lloyd's k-means and configurable cluster and probe counts.
- HNSW with hierarchical graph construction, neighbour diversification and batched distance evaluation.
- Persistent storage for exact and IVF-Flat indexes.
- Command-line interface for index construction, inspection and retrieval.
- Reproducible benchmarks and an interactive semantic search application.

## Benchmark Results

### IVF-Flat

The following results use the fastest tested configuration achieving at least 95% Recall@10 for each dataset size.

| Dataset | nlist | nprobe | Exact (ms) | IVF (ms) | Recall@10 | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| SIFT-1K | 16 | 4 | 0.1406 | 0.0500 | 97.35% | 2.81× |
| SIFT-10K | 100 | 10 | 0.6706 | 0.1475 | 96.95% | 4.55× |
| SIFT-100K | 256 | 16 | 7.8112 | 1.1741 | 98.20% | 6.65× |

<p align="center">
  <img src="results/plots/recall_latency.png" alt="Recall versus mean query latency across three SIFT dataset sizes" width="100%">
</p>

On the 100K dataset, IVF-Flat examined approximately 6,696 database vectors per query on average, skipping 93.30% of the database. The index required 52.53 MB of array storage, compared with 52 MB for exhaustive search.

The choice of `nprobe` determines the trade-off between accuracy and latency. With 256 clusters, reducing `nprobe` to 8 yielded a 12.76× speedup at 92.30% recall. Increasing it to 32 yielded a 3.47× speedup at 99.65% recall.

### Comparison with HNSW

A separate experiment compared all three implementations on SIFT-10K using the same database, queries and timing procedure.

| Metric | Exact | IVF-Flat | HNSW |
|---|---:|---:|---:|
| Recall@10 | 100% | 96.95% | 97.65% |
| Mean latency (ms) | 0.7882 | 0.1597 | 0.2741 |
| P95 latency (ms) | 1.1782 | 0.2052 | 0.3192 |
| Speedup | 1.00× | 4.94× | 2.88× |
| Build time (s) | 0.0038 | 0.8996 | 23.4981 |
| Accounted storage (MB) | 5.200 | 5.292 | 12.498 |
| Mean distance evaluations | 10,000 | 1,181.6 | 395.9 |

The IVF index used `nlist=100` and `nprobe=10`. HNSW used `M=16`, `ef_construction=100` and `ef_search=20`.

<p align="center">
  <img src="results/plots/algorithm_comparison.png" alt="Comparison of exact search, IVF-Flat and HNSW on SIFT-10K" width="100%">
</p>

One observation from this experiment was that reducing the number of distance calculations did not always produce a proportional reduction in execution time. HNSW performed approximately three times fewer distance evaluations than IVF-Flat at comparable recall, but took longer to process a query.

This motivated an optimization to batch neighbour distance calculations during HNSW traversal. A controlled experiment on the same graph reduced mean query latency by 39.35% at `ef_search=20`, while preserving the retrieved results.

The implementation details and complete experimental analysis are available in [DESIGN.md](DESIGN.md).

### Experimental Setup

| Parameter | Value |
|---|---|
| Dataset | SIFT-128 Euclidean |
| Database sizes | 1,000 / 10,000 / 100,000 |
| Query count | 200 |
| K | 10 |
| Random seed | 42 |
| Warm-up queries | 10 |
| Timing repetitions | 3 |
| Build repetitions | 3 |

Database subsets were generated using a seeded permutation, with each larger subset containing the smaller subsets. Exact ground truth was generated separately for each database size.

Query latency includes the retrieval operations performed inside the engine. Data loading, embedding inference and ground-truth generation were excluded from the ANN benchmarks.

Speedup is calculated relative to the exact baseline measured during the corresponding experiment. Storage measurements include resident NumPy arrays and, for HNSW, an estimate of the Python objects used to represent the graph.

## Installation

Clone the repository and enter the project directory.

```bash
git clone https://github.com/rishav-iitr29/VectorForge.git
cd VectorForge
```

Create and activate a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies.

```bash
python -m pip install -r requirements.txt
```

The core search engine uses NumPy and the Python standard library. The remaining dependencies support testing, benchmarking, visualization and the semantic search application.

## Quick Start

A small example dataset is provided in [sample.json](sample.json).

### Exact Search

```bash
python -m vectorforge search \
  --data sample.json \
  --query 1 0 \
  --k 3 \
  --metric euclidean
```

Expected results:

| Rank | ID | Distance |
|---:|---:|---:|
| 1 | 42 | 0.000000 |
| 2 | 19 | 1.000000 |
| 3 | 35 | 1.414214 |

The supported metrics for exact search are `euclidean`, `cosine` and `dot`.

### Build an IVF-Flat Index

```bash
python -m vectorforge build \
  --data sample.json \
  --type ivf \
  --nlist 2 \
  --output data/indexes/sample_ivf.npz
```

### Search a Saved Index

```bash
python -m vectorforge search \
  --index data/indexes/sample_ivf.npz \
  --query 1 0 \
  --k 3 \
  --nprobe 2
```

### Inspect an Index

```bash
python -m vectorforge info \
  --index data/indexes/sample_ivf.npz
```

The inspection command displays the number of vectors, dimensions, cluster statistics and array storage requirements.

### Python Interface

The search algorithms can also be used directly through Python.

```python
from vectorforge.store import VectorStore
from vectorforge.search import exact_search
from vectorforge.ivf import IVFFlat
from vectorforge.hnsw import HNSW

store = VectorStore(dimension=2)

store.add_batch(
    [42, 7, 19, 35, 11],
    [[1, 0], [3, 0], [1, 1], [0, 1], [-1, 0]]
)

query = [1, 0]

# Exact search
ids, scores = exact_search(store, query, k=3)

# IVF-Flat
ivf = IVFFlat(nlist=2).build(store)
ids, scores, candidates = ivf.search(query, k=3, nprobe=2)

# HNSW
hnsw = HNSW(M=4, ef_construction=20).build(store)
ids, scores, evaluations = hnsw.search(query, k=3, ef_search=5)
```

## Application: Semantic Research Paper Search

To demonstrate the engine on a practical retrieval task, I built an application that searches scientific papers from the SciFact dataset using natural-language queries.

<p align="center">
  <img src="assets/semantic_search.png" alt="VectorForge semantic research paper search application" width="100%">
</p>

The application uses `all-MiniLM-L6-v2` to generate 384-dimensional embeddings. Documents are divided into overlapping passages, embedded and indexed using VectorForge's IVF-Flat implementation.

Both document and query embeddings are normalized. For unit vectors, squared Euclidean distance and cosine similarity satisfy

$$
\|x-q\|^2 = 2 - 2\cos(x,q)
$$

This allows the Euclidean IVF implementation to perform cosine-equivalent ranking over the retrieved candidates.

Matching passages are mapped back to their original papers, retaining the highest-scoring passage from each document.

### Application Statistics

| Metric | Value |
|---|---:|
| Research papers | 5,183 |
| Indexed passages | 9,651 |
| Embedding dimensions | 384 |
| Embedding generation time | 35.96 s |
| Index file size | 15.10 MB |
| Evaluation queries | 300 |
| Hit Rate@10 | 76.00% |
| Document Recall@10 | 74.83% |
| MRR@10 | 0.5774 |
| NDCG@10 | 0.6160 |
| Mean vector retrieval latency | 0.4802 ms |
| Mean end-to-end processing latency | 7.7245 ms |

The semantic evaluation uses the relevance judgments supplied with SciFact. These metrics measure document relevance, whereas the SIFT benchmarks measure agreement with exhaustive nearest-neighbour search.

### Running the Application

Download the SciFact dataset.

```bash
mkdir -p data/semantic

curl -fL --retry 3 \
  https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip \
  -o data/semantic/scifact.zip

unzip -o data/semantic/scifact.zip -d data/semantic
```

Prepare the corpus and generate embeddings.

```bash
python -m demo.prepare_corpus
python -m demo.embed
```

Build the semantic search index.

```bash
python -m vectorforge build \
  --data data/semantic/embeddings.npz \
  --type ivf \
  --nlist 100 \
  --max-iter 20 \
  --seed 42 \
  --output data/indexes/semantic_ivf.npz
```

Launch the application.

```bash
python -m streamlit run demo/app.py
```

Open `http://localhost:8501` in a browser.

Example queries:

- Can meditation improve sleep in elderly people?
- How does exercise affect cognition in older adults?
- What are the effects of physical activity on Alzheimer's disease?

The first execution requires an internet connection to download the pretrained embedding model.

## Reproducing the Benchmarks

### 1. Download SIFT

```bash
mkdir -p data/raw

curl -fL --retry 3 -C - \
  https://ann-benchmarks.com/sift-128-euclidean.hdf5 \
  -o data/raw/sift-128-euclidean.hdf5
```

### 2. Configure numerical backend threads

The following environment variables were used during benchmarking to request single-threaded execution from the numerical backends.

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
```

### 3. Prepare datasets and ground truth

```bash
python -m benchmarks.prepare_data
python -m benchmarks.benchmark_exact
python -m benchmarks.verify_ground_truth
```

### 4. Run the retrieval experiments

```bash
python -m benchmarks.benchmark_ivf
python -m benchmarks.benchmark_comparison
python -m benchmarks.benchmark_optimization
```

### 5. Generate performance plots

```bash
python -m benchmarks.plot_results
python -m benchmarks.plot_comparison
```

### 6. Evaluate semantic retrieval

After preparing the semantic search application:

```bash
python -m benchmarks.evaluate_semantic
```

Benchmark scripts write their outputs to `results/`. Re-running them replaces the corresponding generated measurements.

### Recorded Results

| Experiment | Results |
|---|---|
| Exact search baseline | [CSV](results/exact_baseline.csv) |
| IVF parameter sweep | [CSV](results/ivf_benchmark.csv) |
| Three-way algorithm comparison | [CSV](results/comparison/comparison.csv) |
| HNSW optimization experiment | [CSV](results/optimization/hnsw_optimization.csv) |
| Semantic retrieval evaluation | [CSV](results/semantic/semantic_evaluation.csv) |
| Performance figures | [Plots](results/plots/) |

## Testing

Run the complete test suite from the project root.

```bash
python -m pytest -v
```

The test suite contains 58 automated tests.

| Component | Tests |
|---|---:|
| Exact search and vector storage | 15 |
| K-means and IVF-Flat | 14 |
| Index persistence | 12 |
| HNSW | 17 |

Additional experimental checks include independent verification of 600 exact ground-truth queries, full-probe IVF equivalence and retrieval consistency before and after index serialization.

## Project Structure

```text
VectorForge/
├── vectorforge/
│   ├── store.py              # Vector storage and validation
│   ├── metrics.py            # Similarity and distance functions
│   ├── search.py             # Exact search and Top-K selection
│   ├── kmeans.py             # Batched Lloyd's algorithm
│   ├── ivf.py                # IVF-Flat implementation
│   ├── hnsw.py               # HNSW implementation
│   └── cli.py                # Command-line interface
├── benchmarks/               # Dataset preparation and experiments
├── demo/                     # Semantic search application
├── tests/                    # Automated correctness tests
├── results/                  # Measurements and performance plots
├── assets/                   # Architecture and application images
├── sample.json               # Example dataset
├── requirements.txt
├── DESIGN.md
└── README.md
```

## Limitations and Future Work

The current implementation is designed for in-memory retrieval. IVF-Flat requires rebuilding the index after modifying the underlying vector store. HNSW is available through the Python interface and its graph is constructed in memory.

The HNSW implementation uses Python adjacency lists, which introduce considerable storage and traversal overhead. Performance measurements are specific to the hardware, implementation and datasets used in these experiments.

The next planned extension is IVF with Product Quantization (IVF-PQ), which would allow the original database vectors to be represented using compact codes. Other areas for improvement include incremental index updates, packed graph storage and parallel query processing.

## References

- [ANN Benchmarks](https://ann-benchmarks.com/)
- [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs — Malkov and Yashunin](https://arxiv.org/abs/1603.09320)
- [Product Quantization for Nearest Neighbor Search — Jégou et al.](https://doi.org/10.1109/TPAMI.2010.57)
- [BEIR Benchmark](https://github.com/beir-cellar/beir)
- [SciFact](https://github.com/allenai/scifact)
- [Sentence Transformers — all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)