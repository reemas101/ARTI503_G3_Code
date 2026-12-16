"""One-image-at-a-time baseline."""

from time import perf_counter

from .image_pipeline import PipelineConfig, process_image, limit_internal_threads


def run(paths, config: PipelineConfig):
    limit_internal_threads()
    start = perf_counter()
    results = [process_image(p, config) for p in paths]
    return perf_counter() - start, results
