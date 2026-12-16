"""Recursive D-Fire inventory, validation, and deterministic nested subsets."""

import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def candidate_paths(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    return sorted((p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS),
                  key=lambda p: p.relative_to(root).as_posix().casefold())


def audit_dataset(root: Path, report: Path, source_url: str, license_name: str) -> dict:
    root = root.resolve()
    paths = candidate_paths(root)
    hashes = {}
    usable = []
    duplicates = []
    corrupt = []
    extensions = Counter()
    for path in paths:
        rel = path.relative_to(root).as_posix()
        extensions[path.suffix.lower()] += 1
        try:
            data = path.read_bytes()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.size == 0:
                raise ValueError("OpenCV cannot decode image")
        except (OSError, ValueError, cv2.error) as exc:
            corrupt.append({"path": rel, "error": str(exc)})
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest in hashes:
            duplicates.append({"path": rel, "same_bytes_as": hashes[digest]})
        else:
            hashes[digest] = rel
            usable.append(rel)
    result = {"audited_at_utc": datetime.now(timezone.utc).isoformat(), "source_url": source_url,
              "license": license_name, "root": str(root), "candidate_images": len(paths),
              "readable_images": len(paths) - len(corrupt), "unique_usable_images": len(usable),
              "extensions": dict(extensions), "corrupt": corrupt, "byte_duplicates": duplicates,
              "usable_relative_paths": usable}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_audited_paths(root: Path, report: Path, seed: int = 503) -> list[Path]:
    data = json.loads(report.read_text(encoding="utf-8"))
    root = root.resolve()
    if Path(data["root"]) != root:
        raise ValueError("Audit was made for another dataset root; rerun inspect-data")
    paths = [root / rel for rel in data["usable_relative_paths"]]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} audited images are missing, e.g. {missing[0]}")
    random.Random(seed).shuffle(paths)
    return paths


def subset_fingerprint(paths: list[Path], root: Path) -> str:
    text = "\n".join(p.relative_to(root).as_posix() for p in paths)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
