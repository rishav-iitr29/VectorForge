import csv
import time
import numpy as np

from pathlib import Path

from vectorforge.store import VectorStore
from vectorforge.hnsw import HNSW


DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results/optimization")

K = 10
SEED = 42
WARMUP = 10
REPEATS = 3

EF_VALUES = [10, 20, 40, 80, 100, 200]

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(DATA_DIR / "sift_10000.npz") as data:
        vectors = data["vectors"]
        ids = data["ids"]

    with np.load(DATA_DIR / "queries.npz") as data:
        queries = data["queries"]

    ground_truth = np.load(
        DATA_DIR / "ground_truth_10000.npy"
    )

    store = VectorStore(128)
    store.add_batch(ids, vectors)

    index = HNSW(
        M=16,
        ef_construction=100,
        seed=SEED
    )

    print("Building shared HNSW graph...")

    start = time.perf_counter()
    index.build(store)
    build_time = time.perf_counter() - start

    print(f"Build time: {build_time:.4f} s")

    methods = {
        "original": index._search_layer,
        "batched": index._search_layer_batched
    }

    rows = []

    for ef in EF_VALUES:
        print(f"\n--- ef_search = {ef} ---")

        timings = {
            "original": [],
            "batched": []
        }

        recalls = {}
        evaluations = {}
        reference = []

        # Verify equivalence and calculate recall
        for name, method in methods.items():
            index._search_layer_batched = method

            overlaps = []
            counts = []

            for i, query in enumerate(queries):
                ids, scores, count = index.search(
                    query, K, ef_search=ef
                )

                if name == "original":
                    reference.append((ids, scores, count))
                else:
                    old_ids, old_scores, old_count = reference[i]

                    assert np.array_equal(ids, old_ids)
                    assert np.allclose(scores, old_scores)
                    assert count == old_count

                overlap = np.intersect1d(
                    ids, ground_truth[i]
                ).size

                overlaps.append(overlap / K)
                counts.append(count)

            recalls[name] = np.mean(overlaps)
            evaluations[name] = np.mean(counts)

        # Alternate execution order across passes
        for repeat in range(REPEATS):
            order = ["original", "batched"]

            if repeat % 2 == 1:
                order.reverse()

            for name in order:
                index._search_layer_batched = methods[name]

                for query in queries[:WARMUP]:
                    index.search(query, K, ef_search=ef)

                for query in queries:
                    start = time.perf_counter()

                    index.search(query, K, ef_search=ef)

                    elapsed = time.perf_counter() - start

                    timings[name].append(elapsed * 1000)

        original = np.mean(timings["original"])
        batched = np.mean(timings["batched"])

        original_p95 = np.percentile(
            timings["original"], 95
        )

        batched_p95 = np.percentile(
            timings["batched"], 95
        )

        speedup = original / batched
        reduction = (1 - batched / original) * 100

        print(f"Recall@10: {recalls['original']:.4f}")
        print(f"Evaluations: {evaluations['original']:.1f}")
        print(f"Original mean: {original:.4f} ms")
        print(f"Batched mean: {batched:.4f} ms")
        print(f"Original P95: {original_p95:.4f} ms")
        print(f"Batched P95: {batched_p95:.4f} ms")
        print(f"Optimization speedup: {speedup:.2f}x")
        print(f"Latency reduction: {reduction:.2f}%")

        rows.append({
            "dataset_size": len(vectors),
            "dimension": vectors.shape[1],
            "seed": SEED,
            "k": K,
            "M": index.M,
            "ef_construction": index.ef_construction,
            "ef_search": ef,
            "query_count": len(queries),
            "warmup": WARMUP,
            "repeats": REPEATS,
            "recall_at_10": recalls["original"],
            "distance_evaluations": evaluations["original"],
            "original_mean_ms": original,
            "batched_mean_ms": batched,
            "original_p95_ms": original_p95,
            "batched_p95_ms": batched_p95,
            "optimization_speedup": speedup,
            "latency_reduction_pct": reduction
        })

        np.savez(
            RESULTS_DIR / f"ef_{ef}.npz",
            original=timings["original"],
            batched=timings["batched"]
        )


    index._search_layer_batched = methods["batched"]

    output = RESULTS_DIR / "hnsw_optimization.csv"

    with open(output, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()