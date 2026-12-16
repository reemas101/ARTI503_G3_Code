"""One deterministic CPU image pipeline shared by both execution methods.

Resize and Gaussian filtering were adapted from the group's earlier
`Fire Smoke Detection 2.ipynb` (cell 12). Grayscale, Canny edges, and the
histogram were added for the ARTI 503 proposal. No classification code is used.
"""

import os

# Set before importing NumPy/OpenCV in a fresh process.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def limit_internal_threads() -> None:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)


@dataclass(frozen=True)
class PipelineConfig:
    width: int = 256
    height: int = 256
    gaussian_kernel: int = 5
    canny_low: int = 50
    canny_high: int = 150

    def validate(self) -> None:
        if min(self.width, self.height) <= 0:
            raise ValueError("width and height must be positive")
        if self.gaussian_kernel <= 0 or self.gaussian_kernel % 2 != 1:
            raise ValueError("gaussian_kernel must be a positive odd number")
        if not 0 <= self.canny_low < self.canny_high:
            raise ValueError("Canny thresholds must satisfy 0 <= low < high")


def process_image(path: str | Path, config: PipelineConfig, include_histogram: bool = False) -> dict:
    """Decode, process, and return small deterministic result plus stage timings.

    Wall time includes decoding and no output file writes. The digest covers the
    final edge map and 256-bin histogram, so an optimized path can be checked.
    """
    limit_internal_threads()
    config.validate()
    path = Path(path)
    times = {}
    t = perf_counter()
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error) as exc:
        raise ValueError(f"Cannot read image {path}: {exc}") from exc
    times["decode"] = perf_counter() - t
    if image is None or image.size == 0:
        raise ValueError(f"Cannot decode image {path}")

    t = perf_counter()
    image = cv2.resize(image, (config.width, config.height), interpolation=cv2.INTER_AREA)
    times["resize"] = perf_counter() - t
    t = perf_counter()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    times["grayscale"] = perf_counter() - t
    t = perf_counter()
    smooth = cv2.GaussianBlur(gray, (config.gaussian_kernel, config.gaussian_kernel), 0)
    times["gaussian"] = perf_counter() - t
    t = perf_counter()
    edges = cv2.Canny(smooth, config.canny_low, config.canny_high)
    times["edges"] = perf_counter() - t
    t = perf_counter()
    histogram = cv2.calcHist([smooth], [0], None, [256], [0, 256]).astype(np.int32).reshape(256)
    times["histogram"] = perf_counter() - t
    digest = sha256(edges.tobytes() + histogram.tobytes()).hexdigest()
    result = {"path": str(path), "digest": digest, "edge_pixels": int(np.count_nonzero(edges)),
              "timings": times}
    if include_histogram:
        result["histogram"] = histogram.tolist()
    return result
