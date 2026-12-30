import numpy as np


def dot_product(vectors, query):
    return vectors @ query


def euclidean_distance(vectors, query):
    diff = vectors - query
    return np.sqrt(np.sum(diff * diff, axis=1))


def cosine_similarity(vectors, query):
    dot = dot_product(vectors, query)

    vector_norms = np.sqrt(np.sum(vectors * vectors, axis=1))
    query_norm = np.sqrt(np.sum(query * query))

    if query_norm == 0 or np.any(vector_norms == 0):
        raise ValueError("Cosine similarity is undefined for zero vectors")

    return dot / (vector_norms * query_norm)