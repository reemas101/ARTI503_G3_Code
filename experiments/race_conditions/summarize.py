"""Summarize measured race-condition runs without rerunning the experiment."""

import argparse
import csv
import os
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(source: Path, output: Path, plot: Path) -> list[dict]:
    with source.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No race measurements in {source}")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["mode"], int(row["workers"]))].append(row)
    summary = []
    for (mode, workers), group in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        durations = [float(row["elapsed_s"]) for row in group]
        summary.append({
            "mode": mode, "workers": workers, "repetitions": len(group),
            "images": int(group[0]["images"]),
            "mean_s": statistics.mean(durations),
            "stdev_s": statistics.stdev(durations) if len(durations) > 1 else 0.0,
            "incorrect_runs": sum(row["correct"].lower() != "true" for row in group),
            "count_errors": sum(row["actual_count"] != row["expected_count"] for row in group),
            "edge_errors": sum(row["actual_edges"] != row["expected_edges"] for row in group),
            "histogram_errors": sum(row["histogram_matches"].lower() != "true" for row in group),
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    plot.parent.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(plot.parent.parent / ".matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for mode in ("unsafe", "lock", "reduction"):
        group = [row for row in summary if row["mode"] == mode]
        ax.errorbar([row["workers"] for row in group], [row["mean_s"] for row in group],
                    yerr=[row["stdev_s"] for row in group], marker="o", capsize=3,
                    label=mode)
    ax.set(xlabel="Worker processes", ylabel="Wall time (s), mean ± sample SD",
           title=f"Shared-statistics experiment, {summary[0]['images']} D-Fire images")
    ax.set_xticks(sorted({row["workers"] for row in summary}))
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot, dpi=160)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/race_conditions.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/race_summary.csv"))
    parser.add_argument("--plot", type=Path, default=Path("results/plots/race_conditions.png"))
    args = parser.parse_args()
    for item in summarize(args.input, args.output, args.plot):
        print(item)
