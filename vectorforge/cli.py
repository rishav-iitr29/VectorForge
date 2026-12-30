import argparse
import json
import time
import numpy as np

from pathlib import Path

from .store import VectorStore
from .search import exact_search
from .ivf import IVFFlat


def load_data(path):
    path = Path(path)

    if path.suffix == ".json":
        with open(path, "r") as file:
            data = json.load(file)

        vectors = np.asarray(data["vectors"], dtype=np.float32)
        ids = data["ids"]

    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            vectors = data["vectors"]
            ids = data["ids"]

    else:
        raise ValueError("Supported formats: .json and .npz")

    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError("Expected a non-empty vector matrix")

    store = VectorStore(vectors.shape[1])
    store.add_batch(ids, vectors)

    return store


def load_index(path):
    with np.load(path, allow_pickle=False) as data:
        is_ivf = "centroids" in data.files

    if is_ivf:
        return IVFFlat.load(path)

    return VectorStore.load(path)


def build(args):
    output = Path(args.output)

    if output.suffix != ".npz":
        raise ValueError("Output must have a .npz extension")

    if output.resolve() == Path(args.data).resolve():
        raise ValueError("Output must differ from input")

    output.parent.mkdir(parents=True, exist_ok=True)

    store = load_data(args.data)

    print(f"Loaded {len(store.ids)} vectors")
    print(f"Dimension: {store.dimension}")

    start = time.perf_counter()

    if args.type == "ivf":
        index = IVFFlat(
            nlist=args.nlist,
            max_iter=args.max_iter,
            seed=args.seed
        )

        index.build(store)
        index.save(output)

    else:
        store.save(output)

    elapsed = time.perf_counter() - start

    print(f"Index type: {args.type}")
    print(f"Indexing and saving time: {elapsed:.4f} s")
    print(f"File size: {output.stat().st_size / 1e6:.4f} MB")
    print(f"Saved to: {output}")


def search(args):
    if args.index:
        index = load_index(args.index)
    else:
        index = load_data(args.data)

    if args.query_file:
        with np.load(args.query_file, allow_pickle=False) as data:
            queries = data["queries"]

            if not 0 <= args.query_id < len(queries):
                raise ValueError("Invalid query ID")

            query = queries[args.query_id]
    else:
        query = np.asarray(args.query, dtype=np.float32)

    if isinstance(index, IVFFlat):
        if args.metric != "euclidean":
            raise ValueError("IVF supports Euclidean search only")

        nprobe = args.nprobe if args.nprobe is not None else 1

        ids, scores, candidates = index.search(
            query, args.k, nprobe=nprobe
        )

        print("Algorithm: IVF-Flat")
        print(f"nlist: {index.nlist}")
        print(f"nprobe: {nprobe}")
        print(f"Candidates scored: {candidates}")

    else:
        if args.nprobe is not None:
            raise ValueError("nprobe requires an IVF index")

        ids, scores = exact_search(
            index, query, args.k, args.metric
        )

        print("Algorithm: Exact")
        print(f"Candidates scored: {len(index.ids)}")

    print(f"Metric: {args.metric}")
    print(f"Results returned: {len(ids)}")

    print(f"\n{'Rank':<8}{'ID':<12}{'Score':<12}")

    for rank, (idx, score) in enumerate(
        zip(ids, scores), start=1
    ):
        print(f"{rank:<8}{idx:<12}{score:<12.6f}")


def info(args):
    index = load_index(args.index)

    if isinstance(index, IVFFlat):
        store = index.store
        counts = np.diff(index.offsets)

        print("Index type: IVF-Flat")
        print(f"Clusters: {index.nlist}")
        print(f"Smallest cluster: {counts.min()}")
        print(f"Largest cluster: {counts.max()}")
        print(f"Average cluster size: {counts.mean():.2f}")
        print(f"Empty clusters: {np.sum(counts == 0)}")

        overhead = (
            index.centroids.nbytes
            + index.postings.nbytes
            + index.offsets.nbytes
        )

    else:
        store = index
        overhead = 0

        print("Index type: Exact")

    storage = store.vectors.nbytes + store.ids.nbytes

    print(f"Vectors: {len(store.ids)}")
    print(f"Dimension: {store.dimension}")
    print(f"Data type: {store.vectors.dtype}")
    print(f"Vector store: {storage / 1e6:.4f} MB")
    print(f"Index overhead: {overhead / 1e6:.4f} MB")
    print(f"Total array storage: {(storage + overhead) / 1e6:.4f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="VectorForge - Vector Search Engine"
    )

    commands = parser.add_subparsers(required=True)

    # Build command
    build_parser = commands.add_parser(
        "build", help="Build and save an index"
    )

    build_parser.add_argument("--data", required=True)
    build_parser.add_argument("--output", required=True)

    build_parser.add_argument(
        "--type",
        choices=["exact", "ivf"],
        default="exact"
    )

    build_parser.add_argument("--nlist", type=int, default=100)
    build_parser.add_argument("--max-iter", type=int, default=20)
    build_parser.add_argument("--seed", type=int, default=42)

    build_parser.set_defaults(func=build)

    # Search command
    search_parser = commands.add_parser(
        "search", help="Search for nearest neighbours"
    )

    source = search_parser.add_mutually_exclusive_group(
        required=True
    )

    source.add_argument("--data")
    source.add_argument("--index")

    query = search_parser.add_mutually_exclusive_group(
        required=True
    )

    query.add_argument("--query", nargs="+", type=float)
    query.add_argument("--query-file")

    search_parser.add_argument("--query-id", type=int, default=0)
    search_parser.add_argument("--k", type=int, required=True)
    search_parser.add_argument("--nprobe", type=int)

    search_parser.add_argument(
        "--metric",
        choices=["euclidean", "cosine", "dot"],
        default="euclidean"
    )

    search_parser.set_defaults(func=search)

    # Info command
    info_parser = commands.add_parser(
        "info", help="Inspect a saved index"
    )

    info_parser.add_argument("--index", required=True)
    info_parser.set_defaults(func=info)

    args = parser.parse_args()

    try:
        args.func(args)
    except (ValueError, OSError, KeyError, TypeError, EOFError) as error:
        parser.error(str(error))