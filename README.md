# ARTI 503 Group 3: Parallel D-Fire image preprocessing

This repository contains the sequential and parallel versions of one fixed CPU image-processing pipeline. It measures preprocessing time and output correctness; it does not train a fire-detection model.

## Code links

| Version | Implementation | Run command |
| --- | --- | --- |
| Sequential | [`src/sequential.py`](src/sequential.py) | `python main.py benchmark --mode sequential ...` |
| Parallel | [`src/parallel.py`](src/parallel.py) | `python main.py benchmark --mode both ...` |

Both versions call [`src/image_pipeline.py`](src/image_pipeline.py). Each image is decoded, resized to 256 × 256, converted to grayscale, blurred with a 5 × 5 Gaussian kernel, processed with Canny edge detection, and summarized with a 256-bin histogram. The parallel version assigns independent image paths to Python worker processes through `ProcessPoolExecutor`. OpenCV's internal thread count is set to one so that worker-count comparisons are easier to interpret. Worker processes are not reserved physical cores.

## Reproduce the experiments

Use Python 3.12. On Windows, from this repository's root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Download the [D-Fire dataset](https://github.com/gaia-solutions-on-demand/DFireDataset) and place its image folders below `data/input/dfire`. The dataset is not committed to this repository. Audit the local copy before benchmarking:

```powershell
.\.venv\Scripts\python.exe main.py inspect-data
```

For **each device**, use the same audited dataset, pipeline settings, subset seed, matched input sizes, process counts, repetitions, and warm-up policy:

```powershell
.\.venv\Scripts\python.exe main.py benchmark --mode both --sizes 100 1000 5000 10000 20000 --workers 1 2 4 8 --repeats 5 --seed 503 --chunksize 8 --warm-cache --warm-pipeline
```

The benchmark runs the direct sequential loop and the parallel worker counts on the same nested subsets. It compares every parallel image digest against the sequential result and stops on a mismatch. Timed wall time includes image reading and decoding, worker startup, and result collection; it excludes writing charts and files. Raw repetitions, summary statistics, a hardware/environment JSON file, an Excel workbook, and plots are written under `results/`. Keep the complete `results/` directory from **both** machines for the paper. The repository ignores generated results and image data.

The earlier Assignment 2 CPU A run used 100, 1,000, 5,000, 10,000, and 20,000 images. The Stage 3 CPU B run used 100, 1,000, and 5,000 images. Compare only the three matching sizes. Both runs used `--mode both`, `--warm-cache`, and `--warm-pipeline`, so each device has its own sequential baseline and matching settings. The recorded environment files report the same processor model and RAM size for both runs; this comparison does not measure different processor designs.

For a single-image correctness check:

```powershell
.\.venv\Scripts\python.exe main.py verify --image data\input\dfire\PATH_TO_ONE_IMAGE.jpg
```

The full command may take time or be too large for a machine. If one CPU cannot finish all sizes, record exactly which sizes were completed and compare only matched configurations. Do not combine a sequential baseline from a run with different warmup settings with a parallel timing from another run.

## What to send to the report editor

For CPU A and CPU B, send the generated `environment_<run-id>.json`, `timings.csv`, `speedup_<run-id>.csv`, `benchmark_<run-id>.xlsx`, and plots. Also report the CPU model, physical/logical core counts, RAM, OS, power mode, dataset version, and any run that failed or was omitted. The `run_id` identifies one experiment; use the matching files from that run.

## Race-condition experiment

The main pipeline processes images independently and collects results in the parent process. A separate Assignment 2 demonstration compares unsafe shared updates, a lock, and a parent-side reduction:

```powershell
.\.venv\Scripts\python.exe -m experiments.race_conditions.race_demo --size 100 --workers 1 2 4 8 --repeats 3
.\.venv\Scripts\python.exe -m experiments.race_conditions.summarize
```

The unsafe version may occasionally return the expected value by chance. Use the recorded outputs to discuss correctness and debugging rather than claiming that one successful run proves safety.

## Source credit

The resize and Gaussian blur patterns were adapted from the group's earlier course notebook, *Fire Smoke Detection 2.ipynb* (preprocessing cell 12). Grayscale conversion, Canny edges, the histogram, benchmarking, and multiprocessing were assembled for this ARTI 503 project. D-Fire attribution and license information are available from the dataset publisher linked above.
