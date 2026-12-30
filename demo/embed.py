import json
import time
import torch
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DATA_DIR = Path("data/semantic")
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
OUTPUT_PATH = DATA_DIR / "embeddings.npz"

BATCH_SIZE = 32


def main():
    with open(CHUNKS_PATH, encoding="utf-8") as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    texts = [chunk["text"] for chunk in chunks]

    ids = np.array(
        [chunk["chunk_id"] for chunk in chunks],
        dtype=np.int64
    )

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"Device: {device}")
    print(f"Total chunks: {len(texts)}")
    print(f"Batch size: {BATCH_SIZE}")

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device=device
    )

    print("Generating embeddings...")

    if device == "mps":
        torch.mps.synchronize()

    start = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    if device == "mps":
        torch.mps.synchronize()

    elapsed = time.perf_counter() - start

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    # Validate embeddings
    norms = np.sqrt(
        np.sum(embeddings * embeddings, axis=1)
    )

    assert embeddings.shape == (len(chunks), 384)
    assert len(np.unique(ids)) == len(chunks)
    assert np.isfinite(embeddings).all()
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Save embeddings
    np.savez(
        OUTPUT_PATH,
        vectors=embeddings,
        ids=ids
    )

    throughput = len(texts) / elapsed

    print("\n--- Embedding Summary ---")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Data type: {embeddings.dtype}")
    print(f"Embedding time: {elapsed:.2f} s")
    print(f"Throughput: {throughput:.2f} chunks/s")

    print(
        f"Vector storage: "
        f"{embeddings.nbytes / 1e6:.4f} MB"
    )

    print(
        f"Total array storage: "
        f"{(embeddings.nbytes + ids.nbytes) / 1e6:.4f} MB"
    )

    print(
        f"Saved file size: "
        f"{OUTPUT_PATH.stat().st_size / 1e6:.4f} MB"
    )

    print(f"Minimum norm: {norms.min():.6f}")
    print(f"Maximum norm: {norms.max():.6f}")
    print(f"Mean norm: {norms.mean():.6f}")

    print(f"\nSaved to: {OUTPUT_PATH}")
    print("All embedding checks passed")


if __name__ == "__main__":
    main()