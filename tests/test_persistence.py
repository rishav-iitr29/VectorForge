import numpy as np
import pytest

from vectorforge.store import VectorStore
from vectorforge.ivf import IVFFlat
from vectorforge.search import exact_search


@pytest.fixture
def store():
    rng = np.random.default_rng(42)

    vectors = rng.random((500, 16), dtype=np.float32)
    ids = rng.permutation(500)

    s = VectorStore(16)
    s.add_batch(ids, vectors)

    return s


@pytest.fixture
def index(store):
    return IVFFlat(nlist=10).build(store)

def test_store_save_load(store, tmp_path):
    path = tmp_path / "store.npz"

    store.save(path)
    loaded = VectorStore.load(path)

    assert loaded.dimension == store.dimension
    assert np.array_equal(loaded.ids, store.ids)
    assert np.array_equal(loaded.vectors, store.vectors)
    assert loaded.vectors.dtype == np.float32
    assert loaded.ids.dtype == np.int64


def test_store_search_equivalence(store, tmp_path):
    path = tmp_path / "store.npz"

    store.save(path)
    loaded = VectorStore.load(path)

    query = np.ones(16, dtype=np.float32)

    for metric in ["euclidean", "cosine", "dot"]:
        ids1, scores1 = exact_search(
            store, query, 10, metric
        )

        ids2, scores2 = exact_search(
            loaded, query, 10, metric
        )

        assert np.array_equal(ids1, ids2)
        assert np.array_equal(scores1, scores2)


def test_empty_store_persistence(tmp_path):
    store = VectorStore(128)

    path = tmp_path / "empty.npz"

    store.save(path)
    loaded = VectorStore.load(path)

    assert loaded.dimension == 128
    assert loaded.vectors.shape == (0, 128)
    assert loaded.ids.shape == (0,)

def test_ivf_save_load(index, tmp_path):
    path = tmp_path / "index.npz"

    index.save(path)
    loaded = IVFFlat.load(path)

    assert loaded.nlist == index.nlist
    assert loaded.seed == index.seed
    assert loaded.max_iter == index.max_iter
    assert loaded.batch_size == index.batch_size

    assert np.array_equal(
        loaded.centroids, index.centroids
    )
    assert np.array_equal(
        loaded.postings, index.postings
    )
    assert np.array_equal(
        loaded.offsets, index.offsets
    )
    assert np.array_equal(
        loaded.store.vectors, index.store.vectors
    )
    assert np.array_equal(
        loaded.store.ids, index.store.ids
    )


@pytest.mark.parametrize("nprobe", [1, 5, 10])
def test_ivf_search_equivalence(index, tmp_path, nprobe):
    path = tmp_path / "index.npz"

    index.save(path)
    loaded = IVFFlat.load(path)

    rng = np.random.default_rng(123)
    queries = rng.random((20, 16), dtype=np.float32)

    for query in queries:
        ids1, scores1, count1 = index.search(
            query, 10, nprobe
        )

        ids2, scores2, count2 = loaded.search(
            query, 10, nprobe
        )

        assert np.array_equal(ids1, ids2)
        assert np.array_equal(scores1, scores2)
        assert count1 == count2


def test_save_unbuilt_index(tmp_path):
    index = IVFFlat(nlist=10)

    with pytest.raises(ValueError):
        index.save(tmp_path / "index.npz")

def test_corrupted_offsets(index, tmp_path):
    path = tmp_path / "index.npz"

    index.save(path)

    with np.load(path) as data:
        arrays = dict(data)

    arrays["offsets"][-1] = 99999

    np.savez(path, **arrays)

    with pytest.raises(ValueError, match="boundaries"):
        IVFFlat.load(path)


def test_duplicate_postings(index, tmp_path):
    path = tmp_path / "index.npz"

    index.save(path)

    with np.load(path) as data:
        arrays = dict(data)

    arrays["postings"][0] = arrays["postings"][1]

    np.savez(path, **arrays)

    with pytest.raises(ValueError, match="postings"):
        IVFFlat.load(path)


def test_invalid_centroids(index, tmp_path):
    path = tmp_path / "index.npz"

    index.save(path)

    with np.load(path) as data:
        arrays = dict(data)

    arrays["centroids"][0, 0] = np.nan

    np.savez(path, **arrays)

    with pytest.raises(ValueError, match="centroids"):
        IVFFlat.load(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        IVFFlat.load(tmp_path / "missing.npz")