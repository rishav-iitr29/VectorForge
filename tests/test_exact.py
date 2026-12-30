import numpy as np
import pytest

from vectorforge.store import VectorStore
from vectorforge.search import exact_search


@pytest.fixture
def store():
    s = VectorStore(2)
    s.add_batch(
        [42, 7, 19],
        [[1, 0], [3, 0], [1, 1]]
    )
    return s


def test_euclidean(store):
    ids, scores = exact_search(store, [1, 0], 2, "euclidean")

    assert ids.tolist() == [42, 19]
    assert np.allclose(scores, [0, 1])


def test_cosine(store):
    ids, scores = exact_search(store, [1, 0], 2, "cosine")

    assert ids.tolist() == [7, 42]
    assert np.allclose(scores, [1, 1])


def test_dot_product(store):
    ids, scores = exact_search(store, [1, 0], 2, "dot")

    assert ids.tolist() == [7, 19]
    assert np.allclose(scores, [3, 1])


def test_duplicate_id(store):
    with pytest.raises(ValueError):
        store.add_batch([99, 42], [[2, 3], [4, 5]])

    assert store.ids.tolist() == [42, 7, 19]


def test_duplicate_within_batch(store):
    with pytest.raises(ValueError):
        store.add_batch([8, 8], [[2, 3], [4, 5]])


def test_dimension_mismatch(store):
    with pytest.raises(ValueError):
        store.add_batch([99], [[1, 2, 3]])


def test_invalid_query_dimension(store):
    with pytest.raises(ValueError):
        exact_search(store, [1, 2, 3], 2)


@pytest.mark.parametrize("k", [0, -1, 4])
def test_invalid_k(store, k):
    with pytest.raises(ValueError):
        exact_search(store, [1, 0], k)


def test_zero_cosine_query(store):
    with pytest.raises(ValueError):
        exact_search(store, [0, 0], 2, "cosine")


def test_non_finite_vector(store):
    with pytest.raises(ValueError):
        store.add_batch([99], [[np.nan, 1]])


def test_empty_store():
    empty = VectorStore(2)

    with pytest.raises(ValueError):
        exact_search(empty, [1, 0], 1)


def test_invalid_metric(store):
    with pytest.raises(ValueError):
        exact_search(store, [1, 0], 2, "manhattan")


def test_tie_breaking():
    s = VectorStore(2)
    s.add_batch(
        [30, 10, 20],
        [[1, 0], [1, 0], [1, 0]]
    )

    ids, scores = exact_search(s, [1, 0], 2)

    assert ids.tolist() == [10, 20]
    assert np.allclose(scores, [0, 0])