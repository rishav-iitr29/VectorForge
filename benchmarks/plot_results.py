import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.ticker import PercentFormatter


RESULTS = Path("results/ivf_benchmark.csv")
PLOTS = Path("results/plots")

PLOTS.mkdir(parents=True, exist_ok=True)

SIZES = [1000, 10000, 100000]
COLORS = ["#2563EB", "#EA580C"]
EXACT_COLOR = "#334155"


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
    "lines.linewidth": 2,
    "lines.markersize": 6
})


with open(RESULTS, newline="") as file:
    rows = list(csv.DictReader(file))


def get_data(size):
    subset = [
        row for row in rows
        if int(row["dataset_size"]) == size
    ]

    exact = next(
        row for row in subset
        if row["algorithm"] == "exact"
    )

    groups = {}

    for row in subset:
        if row["algorithm"] == "ivf_flat":
            nlist = int(row["nlist"])
            groups.setdefault(nlist, []).append(row)

    for group in groups.values():
        group.sort(key=lambda row: int(row["nprobe"]))

    return exact, dict(sorted(groups.items()))


def values(group, key):
    return np.array([float(row[key]) for row in group])


def save_plot(fig, name):
    fig.savefig(PLOTS / f"{name}.png", bbox_inches="tight")
    fig.savefig(PLOTS / f"{name}.pdf", bbox_inches="tight")

    plt.close(fig)

    print(f"Saved {name}")


def plot_recall_latency():
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5),
        sharey=True, layout="constrained"
    )

    for ax, size in zip(axes, SIZES):
        exact, groups = get_data(size)

        for color, (nlist, group) in zip(COLORS, groups.items()):
            latency = values(group, "mean_latency_ms")
            recall = values(group, "recall_at_10")

            ax.plot(
                latency, recall,
                marker="o",
                color=color,
                label=f"IVF-{nlist}"
            )

        ax.scatter(
            float(exact["mean_latency_ms"]),
            1.0,
            marker="*",
            s=180,
            color=EXACT_COLOR,
            label="Exact",
            zorder=5
        )

        ax.axhline(
            0.95,
            color="#64748B",
            linestyle=":",
            linewidth=1.5
        )

        eligible = [
            row
            for group in groups.values()
            for row in group
            if float(row["recall_at_10"]) >= 0.95
        ]

        best = min(
            eligible,
            key=lambda row: float(row["mean_latency_ms"])
        )

        x = float(best["mean_latency_ms"])
        y = float(best["recall_at_10"])
        speedup = float(best["speedup"])

        ax.scatter(
            x, y,
            s=150,
            facecolors="none",
            edgecolors="#15803D",
            linewidths=2,
            zorder=6
        )

        ax.annotate(
            f"{speedup:.2f}× at {y:.2%}",
            xy=(x, y),
            xytext=(12, -48),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            color="#15803D",
            arrowprops={
                "arrowstyle": "->",
                "color": "#15803D"
            }
        )

        ax.set_xscale("log")
        ax.set_ylim(0.40, 1.04)
        ax.yaxis.set_major_formatter(PercentFormatter(1))

        ax.set_title(f"SIFT-{size // 1000}K")
        ax.set_xlabel("Mean query latency (ms, log scale)")
        ax.legend(loc="lower right")

    axes[0].set_ylabel("Recall@10")

    fig.suptitle(
        "IVF-Flat — Recall vs. Query Latency",
        fontsize=16,
        fontweight="bold"
    )

    save_plot(fig, "recall_latency")


def plot_speedup_recall():
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5),
        sharey=True, layout="constrained"
    )

    for ax, size in zip(axes, SIZES):
        _, groups = get_data(size)

        for color, (nlist, group) in zip(COLORS, groups.items()):
            recall = values(group, "recall_at_10")
            speedup = values(group, "speedup")

            ax.plot(
                recall, speedup,
                marker="o",
                color=color,
                label=f"IVF-{nlist}"
            )

        ax.axhline(
            1,
            color=EXACT_COLOR,
            linestyle="--",
            label="Exact baseline"
        )

        ax.axvline(
            0.95,
            color="#15803D",
            linestyle=":",
            linewidth=1.5,
            label="95% recall"
        )

        ax.set_yscale("log")
        ax.set_xlim(0.40, 1.03)
        ax.xaxis.set_major_formatter(PercentFormatter(1))

        ax.set_title(f"SIFT-{size // 1000}K")
        ax.set_xlabel("Recall@10")
        ax.legend()

    axes[0].set_ylabel("Speedup (×, log scale)")

    fig.suptitle(
        "IVF-Flat — Speedup vs. Recall",
        fontsize=16,
        fontweight="bold"
    )

    save_plot(fig, "speedup_recall")


def plot_index_costs():
    fig, axes = plt.subplots(
        2, 3, figsize=(15, 8),
        layout="constrained"
    )

    for col, size in enumerate(SIZES):
        exact, groups = get_data(size)

        labels = ["Exact"]
        build_times = [float(exact["build_time_s"])]
        memory = [float(exact["memory_bytes"]) / 1e6]

        for nlist, group in groups.items():
            row = group[0]

            labels.append(f"IVF-{nlist}")
            build_times.append(float(row["build_time_s"]))
            memory.append(float(row["memory_bytes"]) / 1e6)

        colors = [EXACT_COLOR] + COLORS

        top = axes[0, col]
        bottom = axes[1, col]

        bars = top.bar(labels, build_times, color=colors)

        top.set_yscale("log")
        top.set_title(f"SIFT-{size // 1000}K")
        top.set_ylabel("Build time (s, log scale)")
        top.margins(y=0.25)

        top.bar_label(bars, fmt="%.4f", padding=4)

        bars = bottom.bar(labels, memory, color=colors)

        bottom.set_ylabel("Array storage (MB)")
        bottom.set_ylim(0, max(memory) * 1.2)

        bottom.bar_label(bars, fmt="%.4f", padding=4)

    fig.suptitle(
        "Index Construction and Storage Costs",
        fontsize=16,
        fontweight="bold"
    )

    save_plot(fig, "index_costs")


def plot_candidates_speedup():
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5),
        sharey=True, layout="constrained"
    )

    for ax, size in zip(axes, SIZES):
        _, groups = get_data(size)

        for color, (nlist, group) in zip(COLORS, groups.items()):
            fraction = values(group, "mean_candidates") / size
            speedup = values(group, "speedup")

            ax.plot(
                fraction,
                speedup,
                marker="o",
                color=color,
                label=f"IVF-{nlist}"
            )

        ax.axhline(
            1,
            color=EXACT_COLOR,
            linestyle="--",
            label="Exact baseline"
        )

        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xscale("log")

        ax.set_xticks(
            [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
        )

        ax.set_xticklabels([
            "0.5%", "1%", "2%", "5%",
            "10%", "20%", "50%", "100%"
        ])

        ax.set_xlim(0.0035, 1.15)

        ax.set_title(f"SIFT-{size // 1000}K")
        ax.set_xlabel("Database vectors scored")
        ax.legend()

    axes[0].set_ylabel("Speedup (×, log scale)")

    fig.suptitle(
        "Candidate Fraction vs. Measured Speedup",
        fontsize=16,
        fontweight="bold"
    )

    save_plot(fig, "candidates_speedup")


if __name__ == "__main__":
    plot_recall_latency()
    plot_speedup_recall()
    plot_index_costs()
    plot_candidates_speedup()

    print("\nAll benchmark plots generated successfully")