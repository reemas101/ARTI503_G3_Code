"""Benchmark measurements, aggregation, and hardware identification."""

import csv
import json
import os
import platform
import re
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import psutil


STAGES = ("decode", "resize", "grayscale", "gaussian", "edges", "histogram")


def hardware_info() -> dict:
    import cv2
    cpu_model = platform.processor() or "unknown"
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu_model = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    return {"recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(), "cpu_model": cpu_model,
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cpus": psutil.cpu_count(logical=True),
            "available_logical_cpus": len(psutil.Process().cpu_affinity()) if hasattr(psutil.Process(), "cpu_affinity") else os.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total,
            "python": platform.python_version(), "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(), "opencl_enabled": cv2.ocl.useOpenCL()}


def stage_totals(results: list[dict]) -> dict:
    return {key: sum(r["timings"][key] for r in results) for key in STAGES}


def append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    exists = path.is_file() and path.stat().st_size > 0
    if exists:
        with path.open(newline="", encoding="utf-8") as f:
            old = next(csv.reader(f))
        if old != fields:
            raise ValueError(f"Existing CSV columns differ: {path}")
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["subset_size"], row["mode"], row["workers"])].append(row)
    baselines = {}
    for (size, mode, _), group in groups.items():
        if mode == "sequential":
            baselines[size] = statistics.mean(float(r["elapsed_s"]) for r in group)
    out = []
    for (size, mode, workers), group in sorted(groups.items()):
        values = [float(r["elapsed_s"]) for r in group]
        mean = statistics.mean(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        baseline = baselines.get(size)
        speedup = baseline / mean if baseline else None
        out.append({"subset_size": size, "mode": mode, "workers": workers,
                    "repetitions": len(values), "mean_s": mean, "stdev_s": sd,
                    "throughput_images_s": int(size) / mean,
                    "speedup": speedup if speedup is not None else "",
                    "efficiency": speedup / int(workers) if speedup is not None else ""})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def export_excel(results_dir: Path, run_id: str) -> Path:
    """Make a left-to-right workbook for one completed benchmark run."""
    if re.fullmatch(r"[0-9a-f]{12}", run_id) is None:
        raise ValueError("run_id must be the 12-character ID from an environment file")
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    summary_path = results_dir / f"speedup_{run_id}.csv"
    timings_path = results_dir / "timings.csv"
    with summary_path.open(newline="", encoding="utf-8") as source:
        summary = list(csv.DictReader(source))
    with timings_path.open(newline="", encoding="utf-8") as source:
        runs = [row for row in csv.DictReader(source) if row["run_id"] == run_id]
    if not summary or not runs:
        raise ValueError(f"No complete measurements found for run {run_id}")

    workbook = Workbook()
    summary_sheet = workbook.active
    summary_sheet.title = "Summary"
    run_sheet = workbook.create_sheet("Each run")

    summary_columns = [
        ("subset_size", "Images"), ("mode", "Method"), ("workers", "Workers"),
        ("repetitions", "Runs"), ("mean_s", "Mean (s)"),
        ("stdev_s", "SD (s)"), ("throughput_images_s", "Images / s"),
        ("speedup", "Speedup"), ("efficiency", "Efficiency"),
    ]
    run_columns = [
        ("subset_size", "Images"), ("mode", "Method"), ("workers", "Workers"),
        ("repeat", "Run"), ("elapsed_s", "Time (s)"),
        ("throughput_images_s", "Images / s"),
    ]
    for stage in STAGES:
        run_columns.append((f"{stage}_sum_s", f"{stage} (s)"))

    def fill(sheet, columns, data):
        sheet.sheet_view.rightToLeft = False
        sheet.append([label for _, label in columns])
        for row in data:
            values = []
            for key, _ in columns:
                value = row.get(key, "")
                if value == "":
                    values.append(None)
                elif key in {"mode"}:
                    values.append(value)
                elif key in {"subset_size", "workers", "repetitions", "repeat"}:
                    values.append(int(value))
                else:
                    values.append(float(value))
            sheet.append(values)
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="17365D")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(horizontal="left")
        for index, (_, label) in enumerate(columns, 1):
            sheet.column_dimensions[get_column_letter(index)].width = max(14, len(label) + 4)
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, float):
                    cell.number_format = "0.000"

    fill(summary_sheet, summary_columns, summary)
    fill(run_sheet, run_columns, runs)
    output = results_dir / f"benchmark_{run_id}.xlsx"
    workbook.save(output)
    return output
