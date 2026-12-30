import json
import numpy as np

from pathlib import Path
from transformers import AutoTokenizer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DATA_DIR = Path("data/semantic")
CORPUS_PATH = DATA_DIR / "scifact/corpus.jsonl"
OUTPUT_PATH = DATA_DIR / "chunks.jsonl"

MAX_TOKENS = 256
OVERLAP = 32

def chunk_text(text, tokenizer):
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False
    )

    offsets = encoded["offset_mapping"]

    special_tokens = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    capacity = MAX_TOKENS - special_tokens

    chunks = []
    start = 0

    while start < len(offsets):
        end = min(start + capacity, len(offsets))

        # Avoid splitting a word at the end
        while (
            end < len(offsets)
            and end > start
            and offsets[end][0] == offsets[end - 1][1]
        ):
            end -= 1

        if end == start:
            end = min(start + capacity, len(offsets))

        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        chunk = text[char_start:char_end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(offsets):
            break

        next_start = max(start + 1, end - OVERLAP)

        # Move to the beginning of the overlapping word
        while (
            next_start > start + 1
            and offsets[next_start][0]
            == offsets[next_start - 1][1]
        ):
            next_start -= 1

        start = next_start

    return chunks

def main():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True
    )

    with open(CORPUS_PATH, encoding="utf-8") as file:
        documents = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    chunks = []
    chunks_per_doc = []

    for doc in documents:
        text = f"{doc['title']}\n{doc['text']}"

        passages = chunk_text(text, tokenizer)

        chunks_per_doc.append(len(passages))

        for position, passage in enumerate(passages):
            chunks.append({
                "chunk_id": len(chunks),
                "document_id": doc["_id"],
                "title": doc["title"],
                "chunk_position": position,
                "text": passage
            })

    # Verify actual model input lengths
    lengths = []

    for start in range(0, len(chunks), 128):
        texts = [
            chunk["text"]
            for chunk in chunks[start:start + 128]
        ]

        encoded = tokenizer(
            texts,
            truncation=False,
            padding=False,
            return_length=True,
            verbose=False
        )

        lengths.extend(encoded["length"])

    lengths = np.array(lengths)

    document_ids = {
        chunk["document_id"] for chunk in chunks
    }

    assert len(document_ids) == len(documents)
    assert lengths.max() <= MAX_TOKENS
    assert all(chunk["text"] for chunk in chunks)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    print("\n--- Chunking Summary ---")

    print(f"Original documents: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Unique documents: {len(document_ids)}")

    print(
        f"Average chunks per document: "
        f"{np.mean(chunks_per_doc):.2f}"
    )

    print(f"Maximum chunks per document: {max(chunks_per_doc)}")
    print(f"Mean chunk tokens: {lengths.mean():.2f}")
    print(f"Maximum chunk tokens: {lengths.max()}")
    print(f"Minimum chunk tokens: {lengths.min()}")

    print("\n--- Sample Chunk ---")
    print("Chunk ID:", chunks[0]["chunk_id"])
    print("Document ID:", chunks[0]["document_id"])
    print("Title:", chunks[0]["title"])
    print("Text:", chunks[0]["text"][:300])

    print(f"\nSaved to: {OUTPUT_PATH}")
    print("All chunking checks passed")


if __name__ == "__main__":
    main()