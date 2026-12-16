"""Repeated, comparable workload execution with per-operation timing."""

from pathlib import Path
from uuid import uuid4

from .dataset_loader import load_audited_paths, subset_fingerprint
from .image_pipeline import PipelineConfig, limit_internal_threads, process_image
from .metrics import STAGES, append_csv, export_excel, hardware_info, stage_totals, summarize, write_csv, write_json
from . import sequential, parallel


def benchmark(dataset: Path, audit: Path, results_dir: Path, sizes: list[int], workers: list[int],
              repeats: int, config: PipelineConfig, seed: int = 503, chunksize: int = 8,
              mode: str = "both", warm_cache: bool = False, warm_pipeline: bool = False) -> list[dict]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    config.validate()
    limit_internal_threads()
    dataset = dataset.resolve()
    paths = load_audited_paths(dataset, audit, seed)
    valid_sizes = sorted({n for n in sizes if 0 < n <= len(paths)})
    if not valid_sizes:
        raise ValueError(f"No requested size fits {len(paths)} audited unique usable images")
    run_id = uuid4().hex[:12]
    hardware = hardware_info()
    hardware.update({"run_id": run_id, "dataset": str(dataset), "audit": str(audit.resolve()),
                     "subset_seed": seed, "pipeline": vars(config), "chunksize": chunksize,
                     "warm_cache": warm_cache, "warm_pipeline": warm_pipeline,
                     "io_policy": "image file read and decode included; output writing excluded",
                     "pool_policy": "process startup and result collection included in parallel wall time"})
    write_json(results_dir / f"environment_{run_id}.json", hardware)
    rows = []
    for size in valid_sizes:
        subset = paths[:size]
        if warm_cache:
            # A streaming read warms the OS file cache without retaining all
            # decoded images in Python memory. This is outside timed runs.
            for path in subset:
                with path.open('rb') as f:
                    while f.read(1024 * 1024):
                        pass
        if warm_pipeline:
            for path in subset:
                process_image(path, config)
        fingerprint = subset_fingerprint(subset, dataset)
        reference = None
        for method, count in ([('sequential', 1)] if mode == 'sequential' else
                              [('parallel', n) for n in workers] if mode == 'parallel' else
                              [('sequential', 1)] + [('parallel', n) for n in workers]):
            if method == 'parallel' and count < 1:
                raise ValueError("workers must be positive")
            for repeat in range(1, repeats + 1):
                if method == 'sequential':
                    elapsed, outputs = sequential.run(subset, config)
                else:
                    elapsed, outputs = parallel.run(subset, config, count, chunksize)
                digests = [r['digest'] for r in outputs]
                if reference is None:
                    reference = digests
                elif digests != reference:
                    raise AssertionError(f"Output mismatch: {method}, workers={count}, size={size}, repeat={repeat}")
                stages = stage_totals(outputs)
                row = {"run_id": run_id, "subset_size": size, "subset_sha256": fingerprint,
                       "mode": method, "workers": count, "repeat": repeat, "elapsed_s": elapsed,
                       "throughput_images_s": size / elapsed,
                       **{f"{stage}_sum_s": stages[stage] for stage in STAGES}}
                rows.append(row)
                append_csv(results_dir / "timings.csv", [row])
                print(f"{method:10s} n={size:5d} workers={count:2d} repeat={repeat}/{repeats} {elapsed:.3f}s", flush=True)
    summary = summarize(rows)
    write_csv(results_dir / f"speedup_{run_id}.csv", summary)
    write_csv(results_dir / "speedup.csv", summary)
    print(f"Excel results: {export_excel(results_dir, run_id)}")
    _plot(summary, rows, results_dir / "plots", run_id)
    return summary


def _plot(summary: list[dict], rows: list[dict], directory: Path, run_id: str) -> None:
    import os
    cache = directory.parent / ".matplotlib_cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    modes = sorted({(r['mode'], r['workers']) for r in summary})
    for mode, workers in modes:
        group = sorted((r for r in summary if r['mode'] == mode and r['workers'] == workers),
                       key=lambda r: int(r['subset_size']))
        ax.plot([int(r['subset_size']) for r in group], [r['mean_s'] for r in group], marker='o',
                label=f"{mode} {workers} worker(s)")
    ax.set(xlabel='Unique images', ylabel='Mean wall time (s)', title='D-Fire workload scaling')
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(directory / f"time_{run_id}.png", dpi=160); plt.close(fig)
    speed = [r for r in summary if r['mode'] == 'parallel' and r['speedup'] != '']
    if speed:
        fig, ax = plt.subplots(figsize=(8, 5))
        for size in sorted({r['subset_size'] for r in speed}):
            group = sorted((r for r in speed if r['subset_size'] == size), key=lambda r: int(r['workers']))
            ax.plot([int(r['workers']) for r in group], [r['speedup'] for r in group], marker='o', label=f"{size} images")
        ax.set(xlabel='Worker processes', ylabel='Speedup vs sequential', title='Measured parallel speedup')
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
        fig.savefig(directory / f"speedup_{run_id}.png", dpi=160); plt.close(fig)
    seq = [r for r in rows if r['mode'] == 'sequential']
    if seq:
        size = max(r['subset_size'] for r in seq)
        group = [r for r in seq if r['subset_size'] == size]
        means = [sum(r[f'{s}_sum_s'] for r in group) / len(group) for s in STAGES]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(STAGES, means)
        ax.set(ylabel='Mean summed stage time (s)', title=f'Sequential operations, {size} images')
        fig.tight_layout(); fig.savefig(directory / f"stages_{run_id}.png", dpi=160); plt.close(fig)
