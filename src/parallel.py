"""Independent image tasks in Windows/Linux spawn-compatible processes."""

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from .image_pipeline import PipelineConfig, limit_internal_threads, process_image


def _task(item):
    path, config = item
    return process_image(path, config)


def run(paths, config: PipelineConfig, workers: int, chunksize: int = 8):
    if workers < 1 or chunksize < 1:
        raise ValueError("workers and chunksize must be positive")
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=limit_internal_threads) as executor:
        results = list(executor.map(_task, ((p, config) for p in paths), chunksize=chunksize))
    return perf_counter() - start, results
