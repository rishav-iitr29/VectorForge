import csv
import time
import numpy as np

from pathlib import Path

from vectorforge.store import VectorStore
from vectorforge.ivf import IVFFlat
from vectorforge.search import exact_search


DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")

K = 10
SEED = 42
WARMUP = 10
REPEATS = 3

GRID = {
    1000: {
        16: [1, 2, 4, 8, 16],
        32: [1, 2, 4, 8, 16, 32]
    },
    10000: {
        50: [1, 2, 5, 10, 20, 50],
        100: [1, 2, 5, 10, 20, 50, 100]
    },
    100000: {
        128: [1, 2, 4, 8, 16, 32, 64, 128],
        256: [1, 2, 4, 8, 16, 32, 64, 128, 256]
    }
}

BUILD_REPEATS = 3

def measure_build(build_fn):
    timings = []

    for _ in range(BUILD_REPEATS):
        start = time.perf_counter()

        result = build_fn()

        elapsed = time.perf_counter() - start
        timings.append(elapsed)

    return result, float(np.median(timings)), timings

def measure(search_fn, queries, ground_truth, size):
    latencies = []
    recalls = []
    candidate_counts = []

    # Warm-up
    for query in queries[:WARMUP]:
        search_fn(query)

    # Timed passes
    for repeat in range(REPEATS):
        for i, query in enumerate(queries):
            start = time.perf_counter()

            result = search_fn(query)

            elapsed = time.perf_counter() - start
            latencies.append(elapsed * 1000)

            # Evaluate accuracy outside the timed section
            if repeat == 0:
                ids = result[0]
                count = result[2] if len(result) == 3 else size

                overlap = np.intersect1d(
                    ids, ground_truth[i]
                ).size

                recalls.append(overlap / K)
                candidate_counts.append(count)

    return {
        "recall_at_10": np.mean(recalls),
        "mean_latency_ms": np.mean(latencies),
        "p95_latency_ms": np.percentile(latencies, 95),
        "mean_candidates": np.mean(candidate_counts),
        "latencies": np.array(latencies),
        "recalls": np.array(recalls),
        "candidate_counts": np.array(candidate_counts)
    }

def benchmark(size, grid):
    with np.load(DATA_DIR / f"sift_{size}.npz") as data:
        vectors = data["vectors"]
        ids = data["ids"]

    with np.load(DATA_DIR / "queries.npz") as data:
        queries = data["queries"]

    ground_truth = np.load(
        DATA_DIR / f"ground_truth_{size}.npy"
    )

    assert ground_truth.shape == (len(queries), K)

    rows = []

    # Exact baseline
    def build_store():
        store = VectorStore(vectors.shape[1])
        store.add_batch(ids, vectors)
        return store

    store, store_build_time, store_times = measure_build(
        build_store
    )

    np.save(
        RESULTS_DIR / f"store_build_times_{size}.npy",
        store_times
    )

    store_bytes = store.vectors.nbytes + store.ids.nbytes

    exact = measure(
        lambda q: exact_search(store, q, K),
        queries,
        ground_truth,
        size
    )

    assert exact["recall_at_10"] == 1.0

    baseline = exact["mean_latency_ms"]

    print(f"\nDataset: {size}")
    print(f"Exact mean latency: {baseline:.4f} ms")
    print(f"Exact P95: {exact['p95_latency_ms']:.4f} ms")

    def record(algorithm, metrics, build_time, memory,
               nlist=None, nprobe=None):

        name = f"full_{algorithm}_{size}"

        if nlist is not None:
            name += f"_{nlist}_{nprobe}"

        np.savez(
            RESULTS_DIR / f"{name}.npz",
            latencies=metrics["latencies"],
            recalls=metrics["recalls"],
            candidate_counts=metrics["candidate_counts"]
        )

        rows.append({
            "algorithm": algorithm,
            "dataset_size": size,
            "dimension": vectors.shape[1],
            "metric": "euclidean",
            "dtype": "float32",
            "seed": SEED,
            "query_count": len(queries),
            "repeats": REPEATS,
            "warmup": WARMUP,
            "k": K,
            "nlist": nlist,
            "nprobe": nprobe,
            "training_size": size if nlist else 0,
            "build_repeats": BUILD_REPEATS,
            "max_iter": 20 if nlist else None,
            "batch_size": 2048 if nlist else None,
            "recall_at_10": metrics["recall_at_10"],
            "mean_latency_ms": metrics["mean_latency_ms"],
            "p95_latency_ms": metrics["p95_latency_ms"],
            "build_time_s": build_time,
            "memory_bytes": memory,
            "mean_candidates": metrics["mean_candidates"],
            "speedup": baseline / metrics["mean_latency_ms"]
        })

    record("exact", exact, store_build_time, store_bytes)

    # IVF configurations
    for nlist, probes in grid.items():
        print(f"\nBuilding IVF with nlist={nlist}")

        def build_index():
            current_store = build_store()

            index = IVFFlat(
                nlist=nlist,
                max_iter=20,
                batch_size=2048,
                seed=SEED
            )

            return index.build(current_store)

        index, total_build_time, build_times = measure_build(
            build_index
        )

        np.save(
            RESULTS_DIR / f"ivf_build_times_{size}_{nlist}.npy",
            build_times
        )

        memory = (
            store_bytes
            + index.centroids.nbytes
            + index.postings.nbytes
            + index.offsets.nbytes
        )

        print(f"Build time: {total_build_time:.4f} s")
        print(f"Array storage: {memory / 1e6:.4f} MB")

        for nprobe in probes:
            metrics = measure(
                lambda q: index.search(q, K, nprobe),
                queries,
                ground_truth,
                size
            )

            recall = metrics["recall_at_10"]
            latency = metrics["mean_latency_ms"]
            p95 = metrics["p95_latency_ms"]
            candidates = metrics["mean_candidates"]
            speedup = baseline / latency

            if nprobe == nlist:
                assert recall == 1.0
                assert candidates == size

            print(
                f"nprobe={nprobe:3d} | "
                f"Recall={recall:.4f} | "
                f"Mean={latency:.4f} ms | "
                f"P95={p95:.4f} ms | "
                f"Speedup={speedup:.2f}x | "
                f"Candidates={candidates:.1f}"
            )

            record(
                "ivf_flat",
                metrics,
                total_build_time,
                memory,
                nlist,
                nprobe
            )

    return rows


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = RESULTS_DIR / "ivf_benchmark.csv"

    with open(output, "w", newline="") as file:
        writer = None

        for size, grid in GRID.items():
            rows = benchmark(size, grid)

            if writer is None:
                writer = csv.DictWriter(
                    file,
                    fieldnames=rows[0].keys()
                )
                writer.writeheader()

            writer.writerows(rows)
            file.flush()

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()