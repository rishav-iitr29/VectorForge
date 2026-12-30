import numpy as np
import pytest

from vectorforge.store import VectorStore
from vectorforge.hnsw import HNSW
from vectorforge.search import exact_search


@pytest.fixture(scope="module")
def store():
    rng = np.random.default_rng(42)

    vectors = rng.random((200, 16), dtype=np.float32)
    ids = rng.permutation(200)

    s = VectorStore(16)
    s.add_batch(ids, vectors)

    return s


@pytest.fixture(scope="module")
def index(store):
    return HNSW(
        M=8,
        ef_construction=50,
        seed=42
    ).build(store)


def test_hnsw_hierarchy(index):
    assert len(index.graph[0]) == 200

    assert index.entry_point in index.graph[index.max_level]

    for layer in range(1, index.max_level + 1):
        upper = set(index.graph[layer])
        lower = set(index.graph[layer - 1])

        assert upper.issubset(lower)


def test_hnsw_degree_limits(index):
    for layer, graph in index.graph.items():
        limit = index.M0 if layer == 0 else index.M

        for neighbors in graph.values():
            assert len(neighbors) <= limit


def test_hnsw_valid_edges(index):
    for graph in index.graph.values():
        for node, neighbors in graph.items():
            assert node not in neighbors

            assert len(neighbors) == len(set(neighbors))

            for neighbor in neighbors:
                assert neighbor in graph


def test_hnsw_reproducibility(index, store):
    second = HNSW(
        M=8,
        ef_construction=50,
        seed=42
    ).build(store)

    assert index.max_level == second.max_level
    assert index.entry_point == second.entry_point
    assert index.graph == second.graph


def test_hnsw_search(index):
    query = np.ones(16, dtype=np.float32)

    ids, scores, count = index.search(
        query, k=10, ef_search=30
    )

    assert len(ids) == 10
    assert len(np.unique(ids)) == 10
    assert np.all(np.diff(scores) >= 0)
    assert np.isfinite(scores).all()
    assert count > 0


def test_hnsw_distance_accuracy(index, store):
    query = np.ones(16, dtype=np.float32)

    ids, scores, _ = index.search(
        query, k=10, ef_search=30
    )

    for idx, score in zip(ids, scores):
        row = np.flatnonzero(store.ids == idx)[0]

        diff = store.vectors[row] - query
        expected = np.sqrt(np.sum(diff * diff))

        assert np.isclose(score, expected)


def test_hnsw_small_graph_exact_match():
    store = VectorStore(2)

    store.add_batch(
        [42, 7, 19, 35, 11],
        [[1, 0], [3, 0], [1, 1], [0, 1], [-1, 0]]
    )

    index = HNSW(M=8, ef_construction=20).build(store)

    query = [1, 0]

    exact_ids, exact_scores = exact_search(
        store, query, 3
    )

    ids, scores, _ = index.search(
        query, k=3, ef_search=5
    )

    assert np.array_equal(ids, exact_ids)
    assert np.allclose(scores, exact_scores)


def test_hnsw_local_minimum_escape():
    store = VectorStore(1)

    store.add_batch(
        [0, 1, 2, 3],
        [[1], [7], [5], [10]]
    )

    model = HNSW(M=4)
    model.store = store

    model.graph = {
        0: {
            0: [1],
            1: [0, 2],
            2: [1, 3],
            3: [2]
        }
    }

    query = np.array([10], dtype=np.float32)

    greedy = model._greedy_search(query, 0, 0)

    results, _ = model._search_layer(
        query, [0], ef=2, layer=0
    )

    assert greedy == 1
    assert results[0][1] == 3


@pytest.mark.parametrize("M", [0, 1, -1])
def test_invalid_M(M):
    with pytest.raises(ValueError):
        HNSW(M=M)


def test_invalid_ef_construction():
    with pytest.raises(ValueError):
        HNSW(M=16, ef_construction=5)


def test_invalid_ef_search(index):
    query = np.ones(16)

    with pytest.raises(ValueError):
        index.search(query, k=10, ef_search=5)


def test_invalid_query_dimension(index):
    with pytest.raises(ValueError):
        index.search([1, 2, 3], k=5)


def test_invalid_query_values(index):
    query = np.full(16, np.nan)

    with pytest.raises(ValueError):
        index.search(query, k=5)


def test_unbuilt_hnsw():
    model = HNSW()

    with pytest.raises(ValueError):
        model.search([1, 2], k=1)


def test_empty_hnsw_build():
    store = VectorStore(16)

    with pytest.raises(ValueError):
        HNSW().build(store)