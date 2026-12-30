import numpy as np

from .kmeans import KMeans
from .metrics import euclidean_distance
from .search import top_k
from .store import VectorStore


class IVFFlat:
    def __init__(
        self,
        nlist,
        max_iter=20,
        batch_size=2048,
        seed=42
    ):
        self.nlist = nlist
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.seed = seed

        self.store = None
        self.centroids = None
        self.postings = None
        self.offsets = None

    def build(self, store):
        model = KMeans(
            n_clusters=self.nlist,
            max_iter=self.max_iter,
            batch_size=self.batch_size,
            seed=self.seed
        )

        model.fit(store.vectors)

        labels = model.labels

        postings = np.argsort(
            labels,
            kind="stable"
        ).astype(np.int32)

        counts = np.bincount(
            labels,
            minlength=self.nlist
        )

        offsets = np.zeros(
            self.nlist + 1,
            dtype=np.int64
        )

        offsets[1:] = np.cumsum(counts)

        self.store = store
        self.centroids = model.centroids
        self.postings = postings
        self.offsets = offsets

        return self

    def get_list(self, cluster_id):
        if self.offsets is None:
            raise ValueError("Index has not been built")

        if not 0 <= cluster_id < self.nlist:
            raise ValueError("Invalid cluster ID")

        start = self.offsets[cluster_id]
        end = self.offsets[cluster_id + 1]

        return self.postings[start:end]

    def search(self, query, k, nprobe=1):
        if self.store is None:
            raise ValueError("Index has not been built")

        query = np.asarray(query, dtype=np.float32)

        if query.shape != (self.store.dimension,):
            raise ValueError("Query dimension mismatch")

        if not np.isfinite(query).all():
            raise ValueError("Query must contain finite values")

        if type(k) is not int or not 1 <= k <= len(self.store.ids):
            raise ValueError("Invalid k")

        if type(nprobe) is not int or not 1 <= nprobe <= self.nlist:
            raise ValueError("Invalid nprobe")

        # Step 1: Score centroids
        centroid_distances = euclidean_distance(
            self.centroids, query
        )

        # Step 2: Select nearest centroids
        cluster_ids = np.arange(self.nlist)

        selected_clusters, _ = top_k(
            centroid_distances,
            cluster_ids,
            nprobe
        )

        # Step 3: Gather candidate rows
        candidate_rows = np.concatenate([
            self.get_list(i) for i in selected_clusters
        ])

        candidate_count = len(candidate_rows)

        if candidate_count == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
                0
            )

        # Step 4: Retrieve original vectors and IDs
        candidate_vectors = self.store.vectors[candidate_rows]
        candidate_ids = self.store.ids[candidate_rows]

        # Step 5: Exact scoring within candidates
        distances = euclidean_distance(
            candidate_vectors, query
        )

        # Step 6: Select final neighbours
        effective_k = min(k, candidate_count)

        result_ids, result_scores = top_k(
            distances,
            candidate_ids,
            effective_k
        )

        return result_ids, result_scores, candidate_count

    def save(self, path):
        if self.store is None:
            raise ValueError("Index has not been built")

        np.savez(
            path,
            vectors=self.store.vectors,
            ids=self.store.ids,
            dimension=self.store.dimension,
            centroids=self.centroids,
            postings=self.postings,
            offsets=self.offsets,
            nlist=self.nlist,
            max_iter=self.max_iter,
            batch_size=self.batch_size,
            seed=self.seed
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            index = cls(
                nlist=int(data["nlist"]),
                max_iter=int(data["max_iter"]),
                batch_size=int(data["batch_size"]),
                seed=int(data["seed"])
            )

            dimension = int(data["dimension"])

            store = VectorStore(dimension)
            store.add_batch(data["ids"], data["vectors"])

            index.store = store
            index.centroids = data["centroids"]
            index.postings = data["postings"]
            index.offsets = data["offsets"]

        index._validate_index()

        return index

    def _validate_index(self):
        n = len(self.store.ids)
        d = self.store.dimension

        if not 1 <= self.nlist <= n:
            raise ValueError("Invalid cluster count")

        if self.centroids.shape != (self.nlist, d):
            raise ValueError("Invalid centroid shape")

        if self.centroids.dtype != np.float32:
            raise ValueError("Invalid centroid dtype")

        if not np.isfinite(self.centroids).all():
            raise ValueError("Non-finite centroids")

        if self.postings.shape != (n,):
            raise ValueError("Invalid postings shape")

        if self.postings.dtype != np.int32:
            raise ValueError("Invalid postings dtype")

        if self.offsets.shape != (self.nlist + 1,):
            raise ValueError("Invalid offsets shape")

        if self.offsets.dtype != np.int64:
            raise ValueError("Invalid offsets dtype")

        if self.offsets[0] != 0 or self.offsets[-1] != n:
            raise ValueError("Invalid index boundaries")

        if np.any(self.offsets[1:] < self.offsets[:-1]):
            raise ValueError("Offsets must be non-decreasing")

        if not np.array_equal(
            np.sort(self.postings), np.arange(n)
        ):
            raise ValueError("Invalid or duplicate postings")