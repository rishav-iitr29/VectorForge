import json
import time
import torch
import numpy as np

from collections import Counter
from pathlib import Path
from sentence_transformers import SentenceTransformer

from vectorforge.ivf import IVFFlat


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INDEX_PATH = Path("data/indexes/semantic_ivf.npz")
CHUNKS_PATH = Path("data/semantic/chunks.jsonl")


class SemanticSearch:
    def __init__(self):
        self.device = (
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        self.model = SentenceTransformer(
            MODEL_NAME,
            device=self.device
        )

        self.index = IVFFlat.load(INDEX_PATH)

        self.chunks = {}

        with open(CHUNKS_PATH, encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    chunk = json.loads(line)
                    self.chunks[chunk["chunk_id"]] = chunk

        if set(self.chunks) != set(self.index.store.ids):
            raise ValueError("Index and metadata IDs mismatch")

        counts = Counter(
            chunk["document_id"]
            for chunk in self.chunks.values()
        )

        self.document_count = len(counts)
        self.max_chunks_per_doc = max(counts.values())


    def embed_query(self, query):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        return self.model.encode(
            query.strip(),
            normalize_embeddings=True,
            convert_to_numpy=True
        )


    def search(self, query, k=5, nprobe=10):
        if type(k) is not int or not 1 <= k <= self.document_count:
            raise ValueError("Invalid document count")

        start = time.perf_counter()

        embedding = self.embed_query(query)

        embedding_time = time.perf_counter() - start

        # Retrieve enough chunks to allow deduplication
        chunk_k = min(
            (k - 1) * self.max_chunks_per_doc + 1,
            len(self.chunks)
        )

        start_search = time.perf_counter()

        ids, distances, candidates = self.index.search(
            embedding,
            k=chunk_k,
            nprobe=nprobe
        )

        search_time = time.perf_counter() - start_search

        results = []
        seen = set()

        for chunk_id, distance in zip(ids, distances):
            chunk = self.chunks[int(chunk_id)]

            doc_id = chunk["document_id"]

            if doc_id in seen:
                continue

            seen.add(doc_id)

            similarity = 1 - float(distance) ** 2 / 2

            results.append({
                "document_id": doc_id,
                "chunk_id": int(chunk_id),
                "title": chunk["title"],
                "passage": chunk["text"],
                "similarity": float(
                    np.clip(similarity, -1.0, 1.0)
                )
            })

            if len(results) == k:
                break

        total_time = time.perf_counter() - start

        stats = {
            "embedding_ms": embedding_time * 1000,
            "search_ms": search_time * 1000,
            "total_ms": total_time * 1000,
            "candidates": candidates,
            "total_vectors": len(self.chunks),
            "documents_returned": len(results)
        }

        return results, stats