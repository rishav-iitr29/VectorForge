# VectorForge — Design Document

## 1. Architecture

VectorForge is an in-memory vector search engine implemented in Python and
NumPy. It supports exhaustive search and two approximate nearest-neighbour
algorithms, IVF-Flat and HNSW.

All similarity calculations, clustering, indexing and retrieval algorithms
are implemented from scratch.

<p align="center">
  <img src="assets/architecture.svg" width="850" alt="VectorForge architecture">
</p>

| Module | Responsibility |
|--------|----------------|
| `store.py` | Vector storage, validation and insertion |
| `metrics.py` | Distance and similarity calculations |
| `search.py` | Exact search and Top-K selection |
| `kmeans.py` | Lloyd's k-means clustering |
| `ivf.py` | IVF-Flat construction and retrieval |
| `hnsw.py` | Hierarchical graph construction and traversal |

## 2. Vector Storage

Vectors are stored in a contiguous NumPy matrix of shape `(N, D)` using
`float32`. A separate `int64` array maintains the mapping between internal
row positions and user-provided IDs.

This layout allows vectorized distance calculations while keeping external
identifiers independent of storage order.

For 100,000 vectors with 128 dimensions, the storage requirement is

$$
100000 \times (128 \times 4 + 8) = 52\text{ MB}
$$

Bulk insertion validates dimensionality, ID uniqueness and finite values.
Adding vectors after IVF construction requires rebuilding the index.

## 3. Exact Search

Exact search evaluates every stored vector against the query using one
of three metrics.

| Metric | Expression | Preferred score |
|--------|------------|-----------------|
| Euclidean distance | $\sqrt{\sum_i (x_i-q_i)^2}$ | Lower |
| Dot product | $\sum_i x_iq_i$ | Higher |
| Cosine similarity | $\frac{x \cdot q}{\Vert x\Vert_2 \Vert q\Vert_2}$ | Higher |

Cosine similarity is undefined for zero-norm vectors, which are rejected
during cosine search.

### Top-K selection

Sorting all distances requires $O(N\log N)$ time. VectorForge uses partial
partitioning to determine the K-th score, followed by sorting the selected
results.

Ties at the selection boundary are resolved using ascending vector IDs.
This ensures deterministic results across repeated searches and index
reconstruction.

Exact search also provides the ground truth for evaluating approximate
retrieval.

## 4. IVF-Flat

IVF-Flat partitions the vector space into clusters and restricts each
search to a configurable number of nearby clusters.

<p align="center">
  <img src="assets/ivf_architecture.svg" width="750" alt="IVF-Flat architecture">
</p>

### 4.1 K-means clustering

Centroids are initialized by sampling distinct vector rows using a fixed
random seed. Lloyd's algorithm alternates between assigning vectors to
their nearest centroid and recomputing cluster means.

The objective is to minimize within-cluster squared distance.

$$
J = \sum_{i=1}^{N} \Vert x_i-c_{a(i)}\Vert_2^2
$$

Distance calculations use the identity

$$
\Vert x-c\Vert_2^2 =
\Vert x\Vert_2^2 + \Vert c\Vert_2^2 - 2x^\top c
$$

Since the vector norm is constant across centroids, it can be omitted
during assignment.

Assignments are processed in batches to avoid allocating an
$N \times nlist \times D$ intermediate array. Centroid sums use `float64`
accumulation to reduce numerical error.

Empty clusters retain their previous centroids. Training stops when
centroid movement falls below the tolerance or the iteration limit is
reached.

### 4.2 Index construction

Each vector is assigned to its nearest final centroid. The resulting
inverted lists are represented using three arrays.

| Array | Shape | Data type |
|-------|-------|-----------|
| Centroids | `(nlist, D)` | `float32` |
| Postings | `(N,)` | `int32` |
| Offsets | `(nlist + 1,)` | `int64` |

The vectors belonging to cluster `i` are accessed through

```python
postings[offsets[i]:offsets[i + 1]]
```

Postings store row positions, avoiding duplication of the original vectors.

### 4.3 Query processing

1. Compute distances to all centroids.
2. Select the nearest `nprobe` clusters.
3. Gather candidate vectors from their inverted lists.
4. Compute exact Euclidean distances for the candidates.
5. Return the Top-K results.

If fewer than K candidates are available, all available candidates are
returned.

Increasing `nprobe` generally improves recall at the cost of additional
distance calculations. Probing every cluster produces results equivalent
to exact search.

## 5. HNSW

Hierarchical Navigable Small World (HNSW) organizes vectors into multiple
layers of proximity graphs.

<p align="center">
  <img src="assets/hnsw_architecture.svg" width="750" alt="HNSW architecture">
</p>

### 5.1 Graph construction

Each vector receives a randomly generated maximum level. All vectors
appear in layer 0, while progressively fewer appear in higher layers.

During insertion, greedy traversal locates a suitable entry point.
A broader neighbourhood search then identifies potential connections.

A diversity heuristic selects neighbours in different directions to
improve graph connectivity. Bidirectional connections are added, and
oversized adjacency lists are pruned.

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `M` | 16 | Upper-layer degree limit |
| `M0` | 32 | Base-layer degree limit |
| `ef_construction` | 100 | Construction search breadth |
| `ef_search` | Configurable | Query search breadth |

### 5.2 Query processing

Search begins at the highest layer and greedily moves towards the query.
At layer 0, a broader search maintains two priority queues for unexplored
candidates and retained neighbours.

Increasing `ef_search` allows more extensive graph exploration, reducing
the likelihood of missing nearby vectors.

### 5.3 Batched neighbour scoring

The initial implementation evaluated neighbouring vectors individually.
Repeated Python-level operations introduced considerable overhead.

The optimized implementation gathers unvisited neighbours and computes
their distances together using NumPy.

On SIFT-10K with `ef_search=20`, this reduced mean query latency from
0.4329 ms to 0.2626 ms, a **39.35% reduction**, while preserving retrieval
results.

## 6. Index Persistence

The vector store and IVF-Flat index support serialization through NumPy
`.npz` files.

The saved IVF index contains vectors, IDs, centroids, postings, offsets
and configuration parameters. Loading validates the stored arrays before
reconstructing the index.

On SIFT-100K, loading a saved IVF index took 0.0566 seconds compared
with 9.4922 seconds for reconstruction. All 200 test queries returned
identical results before and after loading.

## 7. Complexity Analysis

Let $N$ denote the number of vectors, $D$ the dimensionality, $C$ the
number of clusters, $P$ the number of probed clusters, $I$ the number
of training iterations and $L$ the number of retrieved candidates.

| Operation | Time complexity |
|-----------|-----------------|
| Exact distance computation | $O(ND)$ |
| Top-K selection | $O(N + K\log K)$ expected |
| K-means training | $O(INCD)$ |
| IVF centroid scoring | $O(CD)$ |
| IVF candidate scoring | $O(LD)$ |
| HNSW distance computation | $O(VD)$ for $V$ evaluations |

For approximately balanced clusters,

$$
L \approx \frac{PN}{C}
$$

IVF-Flat requires $O(CD + N)$ additional storage for centroids and
inverted lists. HNSW requires approximately $O(NM)$ additional graph
storage in expectation.

HNSW traversal also incurs priority queue and graph-access overhead.
Its query performance depends on graph connectivity and data distribution.

## 8. Semantic Search

The application indexes 5,183 scientific papers from SciFact using
`all-MiniLM-L6-v2` embeddings.

Since 71.02% of the documents exceeded the model's 256-token limit,
documents were split into 9,651 overlapping passages.

Document and query embeddings are normalized to unit length. For
normalized vectors,

$$
\Vert x-q\Vert_2^2 = 2-2\cos(x,q)
$$

This allows the existing Euclidean IVF-Flat implementation to retrieve
passages in cosine-equivalent order.

Multiple passages from the same document are consolidated using the
highest-scoring passage.

## 9. Experimental Observations

Three observations stood out during benchmarking.

- **Search breadth strongly affects performance.** On SIFT-100K,
  `nlist=256` and `nprobe=16` achieved 98.20% Recall@10 with a 6.65×
  speedup over exact search.

- **Fewer distance evaluations do not guarantee lower latency.** On
  SIFT-10K, HNSW evaluated fewer distances than IVF-Flat at comparable
  recall, but graph traversal and priority queue operations increased
  execution time.

- **Exhaustive IVF probing can be slower than exact search.** Candidate
  gathering and centroid selection introduce additional overhead when
  most of the database is searched.

Detailed measurements and plots are available in the
[README](README.md) and [results directory](results/).

## 10. Limitations and Future Work

- All vectors and indexes must fit in memory.
- IVF-Flat requires rebuilding after vector insertion.
- Approximate indexes currently support Euclidean distance.
- HNSW persistence is not implemented.
- HNSW benchmarks are limited to 10,000 vectors.
- Memory measurements cover array storage, with Python graph storage
  estimated separately.
- Benchmarks were conducted on a single machine.

The next planned extension is IVF-PQ. Product Quantization would divide
vectors into smaller subvectors and represent each using a learned
codebook, reducing storage requirements at the cost of additional
approximation error.