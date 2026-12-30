import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.ticker import PercentFormatter


RESULTS = Path("results")

COMPARISON = RESULTS / "comparison/comparison.csv"
OPTIMIZATION = RESULTS / "optimization/hnsw_optimization.csv"

PLOTS = RESULTS / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

BLUE = "#2563EB"
ORANGE = "#EA580C"
DARK = "#334155"
GREEN = "#15803D"


plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.2,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "lines.linewidth": 2.2,
    "lines.markersize": 7
})


def read_csv(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def values(rows, key):
    return np.array([float(row[key]) for row in rows])


def save_plot(fig, name):
    fig.savefig(PLOTS / f"{name}.png", bbox_inches="tight")
    fig.savefig(PLOTS / f"{name}.pdf", bbox_inches="tight")

    plt.close(fig)

    print(f"Saved {name}")


rows = read_csv(COMPARISON)
optimization = read_csv(OPTIMIZATION)

exact = next(
    row for row in rows
    if row["algorithm"] == "exact"
)

ivf = sorted(
    [row for row in rows if row["algorithm"] == "ivf_flat"],
    key=lambda row: int(row["nprobe"])
)

hnsw = sorted(
    [row for row in rows if row["algorithm"] == "hnsw"],
    key=lambda row: int(row["ef_search"])
)

optimization.sort(key=lambda row: int(row["ef_search"]))

algorithms = [
    ("IVF-Flat", ivf, BLUE, "o"),
    ("HNSW", hnsw, ORANGE, "s")
]

def plot_algorithm_comparison():
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5),
        layout="constrained"
    )

    left, right = axes

    for name, group, color, marker in algorithms:
        recall = values(group, "recall_at_10")
        latency = values(group, "mean_latency_ms")
        speedup = values(group, "speedup")

        left.plot(
            latency,
            recall,
            color=color,
            marker=marker,
            label=name
        )

        right.plot(
            recall,
            speedup,
            color=color,
            marker=marker,
            label=name
        )

    left.scatter(
        float(exact["mean_latency_ms"]),
        1.0,
        marker="*",
        s=220,
        color=DARK,
        label="Exact",
        zorder=5
    )

    left.axhline(
        0.95,
        color=GREEN,
        linestyle=":",
        label="95% recall"
    )

    left.set_xscale("log")
    left.set_ylim(0.40, 1.05)
    left.yaxis.set_major_formatter(PercentFormatter(1))

    left.set_title("Recall vs. Query Latency")
    left.set_xlabel("Mean latency (ms, log scale)")
    left.set_ylabel("Recall@10")
    left.legend(loc="lower right")

    right.axhline(
        1,
        color=DARK,
        linestyle="--",
        label="Exact baseline"
    )

    right.axvline(
        0.95,
        color=GREEN,
        linestyle=":",
        label="95% recall"
    )

    right.set_yscale("log")
    right.set_xlim(0.40, 1.04)
    right.xaxis.set_major_formatter(PercentFormatter(1))

    right.set_title("Speedup vs. Recall")
    right.set_xlabel("Recall@10")
    right.set_ylabel("Speedup (×, log scale)")
    right.legend(
        loc="lower left",
        frameon=True,
        framealpha=0.95,
        edgecolor="none"
    )

    fig.suptitle(
        "VectorForge — Retrieval Performance on SIFT-10K",
        fontsize=16,
        fontweight="bold"
    )

    save_plot(fig, "algorithm_comparison")


def plot_computational_efficiency():
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5),
        layout="constrained"
    )

    left, right = axes

    for name, group, color, marker in algorithms:
        evaluations = values(
            group, "mean_distance_evaluations"
        )

        recall = values(group, "recall_at_10")
        latency = values(group, "mean_latency_ms")

        left.plot(
            evaluations,
            recall,
            marker=marker,
            color=color,
            label=name
        )

        right.plot(
            evaluations,
            latency,
            marker=marker,
            color=color,
            label=name
        )

    exact_evaluations = float(
        exact["mean_distance_evaluations"]
    )

    left.scatter(
        exact_evaluations,
        1.0,
        marker="*",
        s=220,
        color=DARK,
        label="Exact",
        zorder=5
    )

    right.scatter(
        exact_evaluations,
        float(exact["mean_latency_ms"]),
        marker="*",
        s=220,
        color=DARK,
        label="Exact",
        zorder=5
    )

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Mean distance evaluations (log scale)")
        ax.legend()

    left.set_title("Distance Evaluations vs. Recall")
    left.set_ylabel("Recall@10")
    left.set_ylim(0.40, 1.05)
    left.yaxis.set_major_formatter(PercentFormatter(1))

    right.set_title("Distance Evaluations vs. Latency")
    right.set_ylabel("Mean latency (ms, log scale)")
    right.set_yscale("log")

    fig.suptitle(
        "Computational Efficiency on SIFT-10K",
        fontsize=16,
        fontweight="bold"
    )

    save_plot(fig, "computational_efficiency")

def plot_hnsw_optimization():
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5),
        layout="constrained"
    )

    left, right = axes

    ef = values(optimization, "ef_search").astype(int)

    original = values(
        optimization, "original_mean_ms"
    )

    batched = values(
        optimization, "batched_mean_ms"
    )

    reduction = values(
        optimization, "latency_reduction_pct"
    )

    x = np.arange(len(ef))
    width = 0.36

    left.bar(
        x - width / 2,
        original,
        width,
        color=DARK,
        label="Original HNSW"
    )

    left.bar(
        x + width / 2,
        batched,
        width,
        color=BLUE,
        label="Batched HNSW"
    )

    left.set_xticks(x, ef)
    left.set_xlabel("ef_search")
    left.set_ylabel("Mean query latency (ms)")
    left.set_title("Original vs. Batched Scoring")
    left.legend()

    bars = right.bar(
        x,
        reduction,
        width=0.65,
        color=GREEN
    )

    right.bar_label(
        bars,
        labels=[f"{v:.1f}%" for v in reduction],
        padding=4,
        fontsize=10
    )

    right.set_xticks(x, ef)
    right.set_xlabel("ef_search")
    right.set_ylabel("Mean latency reduction")
    right.set_title("Latency Reduction by Search Breadth")

    right.yaxis.set_major_formatter(
        PercentFormatter(100)
    )

    right.set_ylim(0, max(reduction) * 1.20)

    fig.suptitle(
        "HNSW Optimization — Batched Neighbour Scoring",
        fontsize=16,
        fontweight="bold"
    )

    save_plot(fig, "hnsw_optimization")


if __name__ == "__main__":
    plot_algorithm_comparison()
    plot_computational_efficiency()
    plot_hnsw_optimization()

    print("\nAll comparative plots generated successfully")