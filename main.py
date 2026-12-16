"""Command-line entry point for the ARTI 503 project."""

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from pathlib import Path

from src.benchmark import benchmark
from src.dataset_loader import audit_dataset
from src.image_pipeline import PipelineConfig, limit_internal_threads, process_image
from src.metrics import export_excel

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "input" / "dfire"
DEFAULT_AUDIT = ROOT / "results" / "dataset_audit.json"
SOURCE = "https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo"


def main():
    parser = argparse.ArgumentParser(description="ARTI 503 D-Fire image processing")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect-data", help="decode every image and audit exact byte duplicates")
    inspect.add_argument("--data", type=Path, default=DEFAULT_DATA)
    inspect.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    inspect.add_argument("--source", default=SOURCE)

    bench = sub.add_parser("benchmark", help="run reproducible sequential/parallel timings")
    bench.add_argument("--data", type=Path, default=DEFAULT_DATA)
    bench.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    bench.add_argument("--results", type=Path, default=ROOT / "results")
    bench.add_argument("--mode", choices=("sequential", "parallel", "both"), default="both")
    bench.add_argument("--sizes", type=int, nargs="+", default=[100, 1000, 5000, 10000, 20000])
    bench.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    bench.add_argument("--repeats", type=int, default=5)
    bench.add_argument("--seed", type=int, default=503)
    bench.add_argument("--chunksize", type=int, default=8)
    bench.add_argument("--warm-cache", action="store_true",
                       help="read each subset once outside timing to reduce cold-file bias")
    bench.add_argument("--warm-pipeline", action="store_true",
                       help="process each subset once outside timing before measured runs")
    for p in (bench,):
        p.add_argument("--width", type=int, default=256)
        p.add_argument("--height", type=int, default=256)
        p.add_argument("--gaussian-kernel", type=int, default=5)
        p.add_argument("--canny-low", type=int, default=50)
        p.add_argument("--canny-high", type=int, default=150)

    verify = sub.add_parser("verify", help="compare sequential and parallel output digests")
    verify.add_argument("--image", type=Path, required=True)
    excel = sub.add_parser("export-excel", help="convert one finished run's CSV results to an Excel workbook")
    excel.add_argument("--run-id", required=True)
    excel.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    limit_internal_threads()
    if args.command == "inspect-data":
        result = audit_dataset(args.data, args.audit, args.source, "CC0 1.0 Universal (publisher repository)")
        print(f"Candidates {result['candidate_images']}; readable {result['readable_images']}; "
              f"unique usable {result['unique_usable_images']}; corrupt {len(result['corrupt'])}; "
              f"byte duplicates {len(result['byte_duplicates'])}")
    elif args.command == "benchmark":
        config = PipelineConfig(args.width, args.height, args.gaussian_kernel, args.canny_low, args.canny_high)
        rows = benchmark(args.data, args.audit, args.results, args.sizes, args.workers,
                         args.repeats, config, args.seed, args.chunksize, args.mode,
                         args.warm_cache, args.warm_pipeline)
        for row in rows:
            print(row)
    elif args.command == "export-excel":
        print(f"Excel results: {export_excel(args.results, args.run_id)}")
    else:
        from src.parallel import run as parallel_run
        single = process_image(args.image, PipelineConfig())
        _, multi = parallel_run([args.image], PipelineConfig(), 2)
        if single["digest"] != multi[0]["digest"]:
            raise SystemExit("Output mismatch")
        print(f"Equivalent output digest: {single['digest']}")


if __name__ == "__main__":
    main()
