import numpy as np


class KMeans:
    def __init__(
        self,
        n_clusters,
        max_iter=20,
        tol=1e-4,
        batch_size=2048,
        seed=42
    ):
        if type(n_clusters) is not int or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer")

        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.batch_size = batch_size
        self.seed = seed

        self.centroids = None

        self.labels = None
        self.inertia_history = []
        self.n_iter = 0

    def _initialize_centroids(self, vectors):
        n = len(vectors)

        if self.n_clusters > n:
            raise ValueError("More clusters than vectors")

        rng = np.random.default_rng(self.seed)

        indices = rng.choice(
            n,
            size=self.n_clusters,
            replace=False
        )

        self.centroids = vectors[indices].astype(
            np.float32, copy=False
        )

    def _assign_clusters(self, vectors):
        n = len(vectors)

        labels = np.empty(n, dtype=np.int32)

        centroid_norms = np.sum(
            self.centroids * self.centroids,
            axis=1
        )

        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)

            batch = vectors[start:end]

            scores = batch @ self.centroids.T
            scores *= -2
            scores += centroid_norms

            labels[start:end] = np.argmin(scores, axis=1)

        return labels

    def _update_centroids(self, vectors, labels):
        counts = np.bincount(
            labels,
            minlength=self.n_clusters
        )

        sums = np.zeros(
            self.centroids.shape,
            dtype=np.float64
        )

        np.add.at(sums, labels, vectors)

        new_centroids = self.centroids.copy()

        nonempty = counts > 0

        new_centroids[nonempty] = (
            sums[nonempty] / counts[nonempty, None]
        )

        return new_centroids

    def _compute_inertia(self, vectors, labels):
        inertia = 0.0

        for start in range(0, len(vectors), self.batch_size):
            end = min(start + self.batch_size, len(vectors))

            batch = vectors[start:end]
            assigned = self.centroids[labels[start:end]]

            diff = batch - assigned
            inertia += np.sum(diff * diff, dtype=np.float64)

        return float(inertia)

    def fit(self, vectors, verbose=False):
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2 or vectors.shape[1] == 0:
            raise ValueError("Expected a 2D vector matrix")

        if not np.isfinite(vectors).all():
            raise ValueError("Vectors must be finite")

        if self.max_iter < 1 or self.batch_size < 1:
            raise ValueError("max_iter and batch_size must be positive")

        if self.tol < 0:
            raise ValueError("Tolerance cannot be negative")

        self._initialize_centroids(vectors)

        self.inertia_history = []
        self.n_iter = 0

        labels = self._assign_clusters(vectors)

        for iteration in range(self.max_iter):
            updated = self._update_centroids(vectors, labels)

            movement = updated - self.centroids

            shift = np.sqrt(
                np.sum(movement * movement, axis=1)
            ).max()

            self.centroids = updated
            self.n_iter = iteration + 1

            labels = self._assign_clusters(vectors)

            inertia = self._compute_inertia(vectors, labels)
            self.inertia_history.append(inertia)

            if verbose:
                print(
                    f"Iteration {self.n_iter:02d} | "
                    f"Inertia: {inertia:,.2f} | "
                    f"Shift: {shift:.6f}"
                )

            if shift <= self.tol:
                break

        self.labels = labels

        return self