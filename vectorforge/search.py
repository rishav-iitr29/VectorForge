import numpy as np
from .metrics import (
    dot_product,
    cosine_similarity,
    euclidean_distance
)


def top_k(scores, ids, k, higher_is_better=False):
    n = len(scores)

    if type(k) is not int or not 1 <= k <= n:
        raise ValueError("k must be an integer between 1 and N")

    # Convert every ranking problem into minimization
    ranking = -scores if higher_is_better else scores

    # Find the K-th best score
    threshold = np.partition(ranking, k - 1)[k - 1]

    # Separate strictly better scores from boundary ties
    better = np.flatnonzero(ranking < threshold)
    tied = np.flatnonzero(ranking == threshold)

    remaining = k - len(better)

    # Resolve boundary ties using smaller IDs
    if len(tied) > remaining:
        positions = np.argpartition(ids[tied], remaining - 1)
        tied = tied[positions[:remaining]]

    selected = np.concatenate((better, tied))

    # Sort selected results by score, then ID
    order = np.lexsort((ids[selected], ranking[selected]))
    selected = selected[order]

    return ids[selected], scores[selected]

def exact_search(store, query, k, metric="euclidean"):
    query = np.asarray(query, dtype=np.float32)

    if len(store.ids) == 0:
        raise ValueError("Vector store is empty")

    if query.shape != (store.dimension,):
        raise ValueError("Query dimension mismatch")

    if not np.isfinite(query).all():
        raise ValueError("Query must contain finite values")

    if metric == "euclidean":
        scores = euclidean_distance(store.vectors, query)
        higher_is_better = False

    elif metric == "cosine":
        scores = cosine_similarity(store.vectors, query)
        higher_is_better = True

    elif metric == "dot":
        scores = dot_product(store.vectors, query)
        higher_is_better = True

    else:
        raise ValueError("Unsupported metric")

    return top_k(scores, store.ids, k, higher_is_better)