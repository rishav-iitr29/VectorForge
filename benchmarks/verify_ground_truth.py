import numpy as np
from pathlib import Path


DATA_DIR = Path("data/processed")
SIZES = [1000, 10000, 100000]
K = 10


def main():
    with np.load(DATA_DIR / "queries.npz") as data:
        queries = data["queries"].astype(np.float64)

    for size in SIZES:
        with np.load(DATA_DIR / f"sift_{size}.npz") as data:
            vectors = data["vectors"].astype(np.float64)
            ids = data["ids"]

        ground_truth = np.load(
            DATA_DIR / f"ground_truth_{size}.npy"
        )

        assert ground_truth.shape == (len(queries), K)

        matched = 0

        for i, query in enumerate(queries):
            diff = vectors - query
            distances = np.sum(diff * diff, axis=1)

            # Full sorting with ID-based tie-breaking
            order = np.lexsort((ids, distances))

            expected_ids = ids[order[:K]]

            if np.array_equal(expected_ids, ground_truth[i]):
                matched += 1
            else:
                print(f"Mismatch at query {i}")
                print("Expected:", expected_ids)
                print("Received:", ground_truth[i])

        print(
            f"{size} vectors: "
            f"{matched}/{len(queries)} queries matched"
        )

        assert matched == len(queries)


if __name__ == "__main__":
    main()