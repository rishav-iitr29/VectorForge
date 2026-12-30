import h5py
import numpy as np
from pathlib import Path


SEED = 42
SIZES = [1000, 10000, 100000]
NUM_QUERIES = 200

RAW_PATH = Path("data/raw/sift-128-euclidean.hdf5")
OUTPUT_DIR = Path("data/processed")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    with h5py.File(RAW_PATH, "r") as f:
        train = f["train"][:]
        test = f["test"][:]

    # Shuffle database IDs once
    indices = rng.permutation(len(train))

    # Create nested subsets
    for size in SIZES:
        ids = indices[:size].astype(np.int64)
        vectors = train[ids]

        np.savez(
            OUTPUT_DIR / f"sift_{size}.npz",
            vectors=vectors,
            ids=ids
        )

        print(
            f"Saved {size} vectors | "
            f"Shape: {vectors.shape} | "
            f"Memory: {vectors.nbytes / 1e6:.2f} MB"
        )

    # Select a fixed set of held-out queries
    query_ids = rng.choice(
        len(test),
        size=NUM_QUERIES,
        replace=False
    )

    queries = test[query_ids]

    np.savez(
        OUTPUT_DIR / "queries.npz",
        queries=queries,
        query_ids=query_ids
    )

    print(f"Saved queries | Shape: {queries.shape}")
    print(f"Random seed: {SEED}")


if __name__ == "__main__":
    main()