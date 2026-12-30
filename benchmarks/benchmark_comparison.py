import csv
import sys
import numpy as np

from pathlib import Path

from vectorforge.store import VectorStore
from vectorforge.search import exact_search
from vectorforge.ivf import IVFFlat
from vectorforge.hnsw import HNSW

from benchmarks.benchmark_ivf import (
    measure,
    measure_build,
    K,
    SEED,
    WARMUP,
    REPEATS,
    BUILD_REPEATS
)


DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results/comparison")

SIZE = 10000

NLIST = 100
NPROBES = [1, 2, 5, 10, 20, 50, 100]

M = 16
EF_CONSTRUCTION = 100
EF_SEARCH_VALUES = [10, 20, 40, 80, 100, 200]

def graph_memory(graph):
    seen = set()

    def size(obj):
        obj_id = id(obj)

        if obj_id in seen:
            return 0

        seen.add(obj_id)

        total = sys.getsizeof(obj)

        if isinstance(obj, dict):
            for key, value in obj.items():
                total += size(key)
                total += size(value)

        elif isinstance(obj, (list, tuple, set)):
            for item in obj:
                total += size(item)

        return total

    return size(graph)

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(DATA_DIR / f"sift_{SIZE}.npz") as data:
        vectors = data["vectors"]
        ids = data["ids"]

    with np.load(DATA_DIR / "queries.npz") as data:
        queries = data["queries"]

    ground_truth = np.load(
        DATA_DIR / f"ground_truth_{SIZE}.npy"
    )

    rows = []

    def build_store():
        store = VectorStore(vectors.shape[1])
        store.add_batch(ids, vectors)
        return store

    def record(
        algorithm,
        metrics,
        build_time,
        array_bytes,
        graph_bytes=0,
        nprobe=None,
        ef_search=None
    ):
        speedup = baseline / metrics["mean_latency_ms"]

        name = algorithm

        if nprobe is not None:
            name += f"_nprobe_{nprobe}"

        if ef_search is not None:
            name += f"_ef_{ef_search}"

        np.savez(
            RESULTS_DIR / f"{name}.npz",
            latencies=metrics["latencies"],
            recalls=metrics["recalls"],
            counts=metrics["candidate_counts"]
        )

        count = metrics["mean_candidates"]

        if algorithm == "hnsw":
            evaluations = count
            candidates = None
        elif algorithm == "ivf_flat":
            evaluations = count + NLIST
            candidates = count
        else:
            evaluations = count
            candidates = count

        rows.append({
            "algorithm": algorithm,
            "dataset_size": SIZE,
            "dimension": vectors.shape[1],
            "metric": "euclidean",
            "dtype": "float32",
            "seed": SEED,
            "k": K,
            "query_count": len(queries),
            "warmup": WARMUP,
            "repeats": REPEATS,
            "build_repeats": BUILD_REPEATS,
            "nlist": NLIST if nprobe else None,
            "nprobe": nprobe,
            "training_size": SIZE if nprobe else 0,
            "M": M if ef_search else None,
            "ef_construction": (
                EF_CONSTRUCTION if ef_search else None
            ),
            "ef_search": ef_search,
            "recall_at_10": metrics["recall_at_10"],
            "mean_latency_ms": metrics["mean_latency_ms"],
            "p95_latency_ms": metrics["p95_latency_ms"],
            "speedup": speedup,
            "build_time_s": build_time,
            "array_bytes": array_bytes,
            "estimated_graph_bytes": graph_bytes,
            "estimated_total_bytes": array_bytes + graph_bytes,
            "mean_candidates": candidates,
            "mean_distance_evaluations": evaluations
        })

        print(
            f"{name:23s} | "
            f"Recall={metrics['recall_at_10']:.4f} | "
            f"Mean={metrics['mean_latency_ms']:.4f} ms | "
            f"P95={metrics['p95_latency_ms']:.4f} ms | "
            f"Speedup={speedup:.2f}x | "
            f"Evaluations={evaluations:.1f}"
        )

    print("\n--- Exact Search ---")

    store, exact_build, times = measure_build(build_store)

    np.save(RESULTS_DIR / "exact_build.npy", times)

    store_bytes = store.vectors.nbytes + store.ids.nbytes

    exact = measure(
        lambda q: exact_search(store, q, K),
        queries,
        ground_truth,
        SIZE
    )

    baseline = exact["mean_latency_ms"]

    assert exact["recall_at_10"] == 1.0

    print(f"Build time: {exact_build:.4f} s")
    print(f"Array storage: {store_bytes / 1e6:.4f} MB")

    record("exact", exact, exact_build, store_bytes)


    print("\n--- IVF-Flat ---")

    def build_ivf():
        current_store = build_store()

        return IVFFlat(
            nlist=NLIST,
            seed=SEED
        ).build(current_store)

    ivf, ivf_build, times = measure_build(build_ivf)

    np.save(RESULTS_DIR / "ivf_build.npy", times)

    ivf_bytes = (
        store_bytes
        + ivf.centroids.nbytes
        + ivf.postings.nbytes
        + ivf.offsets.nbytes
    )

    print(f"Build time: {ivf_build:.4f} s")
    print(f"Array storage: {ivf_bytes / 1e6:.4f} MB")

    for nprobe in NPROBES:
        metrics = measure(
            lambda q: ivf.search(q, K, nprobe),
            queries,
            ground_truth,
            SIZE
        )

        if nprobe == NLIST:
            assert metrics["recall_at_10"] == 1.0

        record(
            "ivf_flat",
            metrics,
            ivf_build,
            ivf_bytes,
            nprobe=nprobe
        )


    print("\n--- HNSW ---")

    def build_hnsw():
        current_store = build_store()

        return HNSW(
            M=M,
            ef_construction=EF_CONSTRUCTION,
            seed=SEED
        ).build(current_store)

    hnsw, hnsw_build, times = measure_build(build_hnsw)

    np.save(RESULTS_DIR / "hnsw_build.npy", times)

    graph_bytes = graph_memory(hnsw.graph)

    print(f"Build time: {hnsw_build:.4f} s")
    print(f"Array storage: {store_bytes / 1e6:.4f} MB")
    print(f"Estimated graph storage: {graph_bytes / 1e6:.4f} MB")

    print(
        f"Estimated total storage: "
        f"{(store_bytes + graph_bytes) / 1e6:.4f} MB"
    )

    print(f"Layers: {len(hnsw.graph)}")

    for ef in EF_SEARCH_VALUES:
        metrics = measure(
            lambda q: hnsw.search(q, K, ef_search=ef),
            queries,
            ground_truth,
            SIZE
        )

        record(
            "hnsw",
            metrics,
            hnsw_build,
            store_bytes,
            graph_bytes=graph_bytes,
            ef_search=ef
        )


        output = RESULTS_DIR / "comparison.csv"

    with open(output, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} configurations")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()