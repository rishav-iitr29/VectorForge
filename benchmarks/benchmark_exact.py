import csv
import time
import numpy as np
from pathlib import Path

from vectorforge.store import VectorStore
from vectorforge.search import exact_search


SIZES = [1000, 10000, 100000]
K = 10
SEED = 42
WARMUP = 10
REPEATS = 3

DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")


def benchmark(size, queries):
    print(f"\nBenchmarking {size} vectors...")

    # Load data outside the timed section
    with np.load(DATA_DIR / f"sift_{size}.npz") as data:
        vectors = data["vectors"]
        ids = data["ids"]

    dimension = vectors.shape[1]

    # Measure construction time
    start = time.perf_counter()

    store = VectorStore(dimension)
    store.add_batch(ids, vectors)

    build_time = time.perf_counter() - start

    # Measure resident array storage
    memory_bytes = store.vectors.nbytes + store.ids.nbytes

    # Warm-up
    for query in queries[:WARMUP]:
        exact_search(store, query, K)

    # Measure individual query latencies
    latencies = []

    for repeat in range(REPEATS):
        print(f"  Timing pass {repeat + 1}/{REPEATS}")

        for query in queries:
            start = time.perf_counter()

            exact_search(store, query, K)

            elapsed = time.perf_counter() - start

            latencies.append(elapsed * 1000)

    # Generate ground truth separately
    print("  Generating ground truth...")

    ground_truth = []

    for query in queries:
        result_ids, _ = exact_search(store, query, K)
        ground_truth.append(result_ids)

    ground_truth = np.array(ground_truth)

    np.save(
        DATA_DIR / f"ground_truth_{size}.npy",
        ground_truth
    )

    # Save individual timing measurements
    np.save(
        RESULTS_DIR / f"exact_latencies_{size}.npy",
        np.array(latencies)
    )

    mean_latency = np.mean(latencies)
    p95_latency = np.percentile(latencies, 95)

    print(f"  Build time: {build_time:.6f} s")
    print(f"  Mean latency: {mean_latency:.4f} ms")
    print(f"  P95 latency: {p95_latency:.4f} ms")
    print(f"  Array storage: {memory_bytes / 1e6:.3f} MB")

    return {
        "algorithm": "exact",
        "dataset_size": size,
        "dimension": dimension,
        "metric": "euclidean",
        "dtype": "float32",
        "seed": SEED,
        "query_count": len(queries),
        "repeats": REPEATS,
        "warmup": WARMUP,
        "k": K,
        "nlist": None,
        "nprobe": None,
        "training_size": 0,
        "recall_at_10": 1.0,
        "mean_latency_ms": mean_latency,
        "p95_latency_ms": p95_latency,
        "build_time_s": build_time,
        "memory_bytes": memory_bytes,
        "mean_candidates": size,
        "speedup": 1.0
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(DATA_DIR / "queries.npz") as data:
        queries = data["queries"]

    output_path = RESULTS_DIR / "exact_baseline.csv"

    with open(output_path, "w", newline="") as file:
        writer = None

        for size in SIZES:
            result = benchmark(size, queries)

            if writer is None:
                writer = csv.DictWriter(
                    file,
                    fieldnames=result.keys()
                )
                writer.writeheader()

            writer.writerow(result)
            file.flush()

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()