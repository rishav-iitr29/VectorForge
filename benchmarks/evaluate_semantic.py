import csv
import json
import numpy as np

from pathlib import Path
from collections import defaultdict

from demo.retrieve import SemanticSearch


DATA_DIR = Path("data/semantic/scifact")
RESULTS_DIR = Path("results/semantic")

K = 10
NPROBE = 10


def load_evaluation_data():
    queries = {}

    with open(
        DATA_DIR / "queries.jsonl",
        encoding="utf-8"
    ) as file:
        for line in file:
            if line.strip():
                query = json.loads(line)
                queries[str(query["_id"])] = query["text"]

    qrels = defaultdict(set)

    with open(
        DATA_DIR / "qrels/test.tsv",
        encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file, delimiter="\t")

        for row in reader:
            if float(row["score"]) > 0:
                qrels[row["query-id"]].add(
                    row["corpus-id"]
                )

    return queries, qrels


def evaluate_query(retrieved, relevant):
    relevance = [
        int(doc_id in relevant)
        for doc_id in retrieved
    ]

    hit_1 = int(any(relevance[:1]))
    hit_5 = int(any(relevance[:5]))
    hit_10 = int(any(relevance[:10]))

    recall_5 = sum(relevance[:5]) / len(relevant)
    recall_10 = sum(relevance[:10]) / len(relevant)

    reciprocal_rank = 0.0

    for rank, rel in enumerate(relevance[:10], start=1):
        if rel:
            reciprocal_rank = 1.0 / rank
            break

    dcg = sum(
        rel / np.log2(rank + 1)
        for rank, rel in enumerate(
            relevance[:10], start=1
        )
    )

    ideal_dcg = sum(
        1.0 / np.log2(rank + 1)
        for rank in range(
            1, min(len(relevant), 10) + 1
        )
    )

    return {
        "hit_at_1": hit_1,
        "hit_at_5": hit_5,
        "hit_at_10": hit_10,
        "recall_at_5": recall_5,
        "recall_at_10": recall_10,
        "mrr_at_10": reciprocal_rank,
        "ndcg_at_10": dcg / ideal_dcg
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    queries, qrels = load_evaluation_data()

    print(f"Total available queries: {len(queries)}")
    print(f"Test queries: {len(qrels)}")

    print("\nInitializing semantic search engine...")

    engine = SemanticSearch()

    corpus_ids = {
        str(chunk["document_id"])
        for chunk in engine.chunks.values()
    }

    assert qrels
    assert set(qrels).issubset(queries)

    for relevant in qrels.values():
        assert relevant.issubset(corpus_ids)

    print("Query and document ID checks passed")

    # Warm-up
    for query_id in list(qrels)[:10]:
        engine.search(
            queries[query_id],
            k=K,
            nprobe=NPROBE
        )

    rows = []

    for i, (query_id, relevant) in enumerate(
        qrels.items(), start=1
    ):
        query = queries[query_id]

        results, stats = engine.search(
            query,
            k=K,
            nprobe=NPROBE
        )

        retrieved = [
            str(result["document_id"])
            for result in results
        ]

        metrics = evaluate_query(retrieved, relevant)

        rows.append({
            "query_id": query_id,
            "query": query,
            "relevant_ids": json.dumps(sorted(relevant)),
            "retrieved_ids": json.dumps(retrieved),
            "nprobe": NPROBE,
            "k": K,
            **metrics,
            **stats
        })

        if i % 50 == 0:
            print(f"Evaluated {i}/{len(qrels)} queries")


    output = RESULTS_DIR / "semantic_evaluation.csv"

    with open(output, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n--- Semantic Retrieval Evaluation ---")

    metric_names = [
        "hit_at_1",
        "hit_at_5",
        "hit_at_10",
        "recall_at_5",
        "recall_at_10",
        "mrr_at_10",
        "ndcg_at_10"
    ]

    for metric in metric_names:
        mean = np.mean([row[metric] for row in rows])
        print(f"{metric}: {mean:.4f}")

    print("\n--- Latency Measurements ---")

    for metric in [
        "embedding_ms",
        "search_ms",
        "total_ms"
    ]:
        measurements = [
            row[metric] for row in rows
        ]

        print(
            f"{metric}: "
            f"Mean={np.mean(measurements):.4f} ms | "
            f"P95={np.percentile(measurements, 95):.4f} ms"
        )

    candidates = np.mean([
        row["candidates"] for row in rows
    ])

    print(f"\nMean candidates: {candidates:.2f}")

    print(
        f"Mean database fraction searched: "
        f"{100 * candidates / len(engine.chunks):.2f}%"
    )

    print(f"Queries evaluated: {len(rows)}")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()