"""Assignment 2: isolated shared-statistics race experiment.

The unsafe path deliberately interleaves shared reads and writes. It does not
affect the production benchmark or image pipeline.
"""

import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path

from src.dataset_loader import load_audited_paths
from src.image_pipeline import PipelineConfig, limit_internal_threads, process_image

_counter = _edges = _hist = _lock = _mode = None


def _init(counter, edges, histogram, lock, mode):
    global _counter, _edges, _hist, _lock, _mode
    _counter, _edges, _hist, _lock, _mode = counter, edges, histogram, lock, mode
    limit_internal_threads()


def _work(item):
    path, config = item
    result = process_image(path, config, include_histogram=True)
    if _mode == "lock":
        with _lock:  # one critical section protects all three shared resources
            _counter.value += 1
            _edges.value += result["edge_pixels"]
            for i, value in enumerate(result["histogram"]):
                _hist[i] += value
    elif _mode == "unsafe":
        # Three separate read/modify/write races: count, edge total, histogram.
        old = _counter.value
        time.sleep(0)
        _counter.value = old + 1
        old = _edges.value
        time.sleep(0)
        _edges.value = old + result["edge_pixels"]
        for i, value in enumerate(result["histogram"]):
            _hist[i] = _hist[i] + value
    return (result["edge_pixels"], result["histogram"]) if _mode == "reduction" else None


def experiment(paths, workers, mode, config):
    ctx = mp.get_context("spawn")
    counter = ctx.RawValue("q", 0)
    edges = ctx.RawValue("q", 0)
    histogram = ctx.RawArray("q", 256)
    lock = ctx.Lock()
    start = time.perf_counter()
    with ctx.Pool(workers, initializer=_init, initargs=(counter, edges, histogram, lock, mode)) as pool:
        outputs = pool.map(_work, ((str(p), config) for p in paths), chunksize=1)
    if mode == "reduction":
        # Parent-only accumulation is a safe reduction without shared writes.
        count = len(outputs)
        edge_count = sum(r[0] for r in outputs)
        bins = [sum(r[1][i] for r in outputs) for i in range(256)]
    else:
        count, edge_count, bins = counter.value, edges.value, list(histogram)
    return {"elapsed_s": time.perf_counter() - start, "count": count,
            "edge_pixels": edge_count, "histogram": bins}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/input/dfire"))
    p.add_argument("--audit", type=Path, default=Path("results/dataset_audit.json"))
    p.add_argument("--size", type=int, default=100)
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("results/race_conditions.csv"))
    args = p.parse_args()
    paths = load_audited_paths(args.data, args.audit)[:args.size]
    if len(paths) != args.size:
        raise SystemExit(f"Only {len(paths)} audited images available")
    config = PipelineConfig()
    expected = experiment(paths, 1, "reduction", config)
    rows = []
    for workers in args.workers:
        for mode in ("unsafe", "lock", "reduction"):
            for repeat in range(1, args.repeats + 1):
                result = experiment(paths, workers, mode, config)
                correct = all(result[key] == expected[key] for key in ("count", "edge_pixels", "histogram"))
                row = {"mode": mode, "workers": workers, "repeat": repeat, "images": len(paths),
                       "elapsed_s": result["elapsed_s"], "correct": correct,
                       "actual_count": result["count"], "expected_count": expected["count"],
                       "actual_edges": result["edge_pixels"], "expected_edges": expected["edge_pixels"],
                       "histogram_matches": result["histogram"] == expected["histogram"]}
                rows.append(row)
                print(row, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
