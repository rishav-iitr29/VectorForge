import numpy as np
import pytest

from vectorforge.store import VectorStore
from vectorforge.search import exact_search
from vectorforge.ivf import IVFFlat
from vectorforge.kmeans import KMeans


@pytest.fixture
def store():
    rng = np.random.default_rng(42)

    vectors = rng.random((1000, 16), dtype=np.float32)
    ids = rng.permutation(1000)

    s = VectorStore(16)
    s.add_batch(ids, vectors)

    return s


@pytest.fixture
def index(store):
    return IVFFlat(nlist=10).build(store)

def test_kmeans_reproducibility(store):
    a = KMeans(n_clusters=10).fit(store.vectors)
    b = KMeans(n_clusters=10).fit(store.vectors)

    assert np.array_equal(a.labels, b.labels)
    assert np.allclose(a.centroids, b.centroids)


def test_inertia_decreases(store):
    model = KMeans(n_clusters=10).fit(store.vectors)

    history = np.array(model.inertia_history)

    assert np.all(
        np.diff(history) <= 1e-6 * history[:-1]
    )


def test_invalid_cluster_count(store):
    with pytest.raises(ValueError):
        KMeans(n_clusters=1001).fit(store.vectors)


def test_empty_cluster_handling():
    model = KMeans(n_clusters=3)

    model.centroids = np.array([
        [0, 0],
        [5, 5],
        [10, 10]
    ], dtype=np.float32)

    vectors = np.array([
        [1, 1],
        [2, 2],
        [6, 6]
    ], dtype=np.float32)

    labels = np.array([0, 0, 1])

    updated = model._update_centroids(vectors, labels)

    assert np.allclose(updated[2], [10, 10])


def test_postings_complete(index):
    assert np.array_equal(
        np.sort(index.postings),
        np.arange(1000)
    )

    assert index.offsets[0] == 0
    assert index.offsets[-1] == 1000
    assert np.all(np.diff(index.offsets) >= 0)


@pytest.mark.parametrize("nprobe", [0, -1, 11])
def test_invalid_nprobe(index, nprobe):
    query = np.ones(16, dtype=np.float32)

    with pytest.raises(ValueError):
        index.search(query, 10, nprobe=nprobe)


def test_unbuilt_index():
    index = IVFFlat(nlist=10)

    with pytest.raises(ValueError):
        index.search(np.ones(16), 10)


def test_candidate_count(index):
    query = np.ones(16, dtype=np.float32)

    previous = 0

    for nprobe in range(1, 11):
        _, _, count = index.search(query, 10, nprobe)

        assert count >= previous
        previous = count

    assert previous == 1000


def test_full_probe_equivalence(index, store):
    rng = np.random.default_rng(123)

    queries = rng.random((50, 16), dtype=np.float32)

    for query in queries:
        exact_ids, exact_scores = exact_search(
            store, query, 10
        )

        ids, scores, count = index.search(
            query, 10, nprobe=10
        )

        assert np.array_equal(ids, exact_ids)
        assert np.allclose(scores, exact_scores)
        assert count == 1000


def test_single_probe_can_miss_neighbour():
    store = VectorStore(1)

    store.add_batch(
        [0, 1, 2, 3, 4, 5],
        [[0], [2], [4], [7], [9], [14]]
    )

    index = IVFFlat(nlist=2)

    # Construct a known cluster arrangement
    index.store = store
    index.centroids = np.array(
        [[2], [10]], dtype=np.float32
    )
    index.postings = np.arange(6, dtype=np.int32)
    index.offsets = np.array([0, 3, 6], dtype=np.int64)

    query = [5.75]

    exact_ids, _ = exact_search(store, query, 1)

    one_probe, _, _ = index.search(query, 1, nprobe=1)
    full_probe, _, _ = index.search(query, 1, nprobe=2)

    assert exact_ids.tolist() == [3]
    assert one_probe.tolist() == [2]
    assert full_probe.tolist() == [3]

def test_fewer_candidates_than_k():
    store = VectorStore(1)

    store.add_batch(
        [10, 20, 30],
        [[0], [100], [101]]
    )

    index = IVFFlat(nlist=2).build(store)

    ids, scores, count = index.search(
        [0], k=3, nprobe=1
    )

    assert count == 1
    assert ids.tolist() == [10]
    assert np.allclose(scores, [0])


def test_full_probe_tie_breaking():
    store = VectorStore(2)

    store.add_batch(
        [30, 10, 20, 40],
        [[1, 0], [-1, 0], [0, 1], [0, -1]]
    )

    index = IVFFlat(nlist=2).build(store)

    ids, scores, count = index.search(
        [0, 0], k=2, nprobe=2
    )

    assert ids.tolist() == [10, 20]
    assert np.allclose(scores, [1, 1])
    assert count == 4