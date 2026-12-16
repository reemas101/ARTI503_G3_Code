from pathlib import Path

import cv2
import numpy as np
import pytest

from src.dataset_loader import audit_dataset, load_audited_paths, subset_fingerprint
from src.image_pipeline import PipelineConfig, process_image
from src.parallel import run as parallel_run
from src.sequential import run as sequential_run
from experiments.race_conditions.race_demo import experiment
from src.benchmark import benchmark


def _image(path: Path, seed: int):
    array = np.random.default_rng(seed).integers(0, 256, (80, 120, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), array)


def test_audit_and_nested_subset(tmp_path):
    root = tmp_path / "dfire"
    (root / "train" / "images").mkdir(parents=True)
    (root / "val" / "images").mkdir(parents=True)
    _image(root / "train" / "images" / "a.png", 1)
    _image(root / "val" / "images" / "b.png", 2)
    (root / "val" / "images" / "copy.png").write_bytes((root / "train" / "images" / "a.png").read_bytes())
    (root / "val" / "images" / "bad.png").write_bytes(b"not an image")
    report = tmp_path / "audit.json"
    audit = audit_dataset(root, report, "test", "test")
    assert (audit["candidate_images"], audit["readable_images"], audit["unique_usable_images"]) == (4, 3, 2)
    assert len(audit["corrupt"]) == len(audit["byte_duplicates"]) == 1
    paths = load_audited_paths(root, report)
    assert paths == load_audited_paths(root, report)
    assert subset_fingerprint(paths[:1], root) == subset_fingerprint(paths[:1], root)


def test_sequential_parallel_equivalence(tmp_path):
    paths = [tmp_path / f"{i}.png" for i in range(3)]
    for i, path in enumerate(paths):
        _image(path, i)
    config = PipelineConfig()
    _, sequential = sequential_run(paths, config)
    _, parallel = parallel_run(paths, config, workers=2, chunksize=1)
    assert [r["digest"] for r in sequential] == [r["digest"] for r in parallel]
    assert [r["edge_pixels"] for r in sequential] == [r["edge_pixels"] for r in parallel]
    assert all(sum(process_image(p, config, True)["histogram"]) == 256 * 256 for p in paths)


def test_bad_image_and_configuration(tmp_path):
    path = tmp_path / "bad.jpg"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Cannot decode"):
        process_image(path, PipelineConfig())
    with pytest.raises(ValueError, match="odd"):
        PipelineConfig(gaussian_kernel=4).validate()


def test_safe_shared_statistics(tmp_path):
    paths = [tmp_path / f"race_{i}.png" for i in range(4)]
    for i, path in enumerate(paths):
        _image(path, i + 10)
    config = PipelineConfig(width=64, height=64)
    locked = experiment(paths, 2, "lock", config)
    reduced = experiment(paths, 2, "reduction", config)
    assert locked["count"] == reduced["count"] == 4
    assert locked["edge_pixels"] == reduced["edge_pixels"]
    assert locked["histogram"] == reduced["histogram"]


def test_benchmark_writes_measured_summary(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for i in range(3):
        _image(root / f"{i}.png", i + 20)
    audit = tmp_path / "audit.json"
    audit_dataset(root, audit, "test", "test")
    result_dir = tmp_path / "results"
    summary = benchmark(root, audit, result_dir, [2], [1, 2], 2,
                        PipelineConfig(width=64, height=64), chunksize=1)
    assert len(summary) == 3
    assert all(row["repetitions"] == 2 for row in summary)
    assert (result_dir / "timings.csv").is_file()
    assert (result_dir / "speedup.csv").is_file()
    assert list((result_dir / "plots").glob("*.png"))
