import numpy as np


class VectorStore:
    def __init__(self, dimension: int):
        if type(dimension) is not int or dimension < 1:
            raise ValueError("dimension must be a positive integer")

        self.dimension = dimension
        self.vectors = np.empty((0, dimension), dtype=np.float32)
        self.ids = np.empty(0, dtype=np.int64)

    def add_batch(self, ids, vectors):
        batch_ids = np.asarray(ids)
        batch_vectors = np.asarray(vectors, dtype=np.float32)

        if batch_vectors.ndim != 2 or batch_vectors.shape[1] != self.dimension:
            raise ValueError(f"vectors must have shape (n, {self.dimension})")
        if batch_ids.ndim != 1 or len(batch_ids) != len(batch_vectors):
            raise ValueError("provide one ID per vector")
        if not np.isfinite(batch_vectors).all():
            raise ValueError("vectors must contain only finite values")
        if len(batch_ids) == 0:
            return

        if batch_ids.dtype.kind not in "iu":
            raise ValueError("IDs must be integers")
        if batch_ids.dtype.kind == "u" and batch_ids.max() > np.uint64(
            np.iinfo(np.int64).max
        ):
            raise ValueError("IDs must fit in int64")
        batch_ids = batch_ids.astype(np.int64, copy=False)

        if np.unique(batch_ids).size != batch_ids.size:
            raise ValueError("duplicate ID within the batch")
        if np.isin(batch_ids, self.ids).any():
            raise ValueError("an ID already exists in the store")

        new_vectors = np.concatenate((self.vectors, batch_vectors), axis=0)
        new_ids = np.concatenate((self.ids, batch_ids))
        self.vectors, self.ids = new_vectors, new_ids

    def save(self, path):
        np.savez(
            path,
            vectors=self.vectors,
            ids=self.ids,
            dimension=self.dimension
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            dimension = int(data["dimension"])
            vectors = data["vectors"]
            ids = data["ids"]

        store = cls(dimension)
        store.add_batch(ids, vectors)

        return store