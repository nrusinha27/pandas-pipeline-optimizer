"""Benchmark CSV column pruning and filter pushdown on a generated dataset."""

from __future__ import annotations

import csv
import ctypes
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from optimizer.cli import optimize_source


ROW_COUNT = 500_000
COLUMN_COUNT = 20
RUN_COUNT = 5
VALUE_THRESHOLD = 900_000
POLL_INTERVAL_SECONDS = 0.02
MEBIBYTE = 1024 * 1024
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_PATH = PROJECT_ROOT / "results.csv"


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _WindowsPeakWorkingSet:
    """Read the process lifetime peak working set through the Windows API."""

    def __init__(self, process_id: int) -> None:
        if os.name != "nt":
            raise OSError("Peak-memory measurement in this benchmark requires Windows.")

        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._psapi = ctypes.WinDLL("psapi", use_last_error=True)
        self._kernel32.OpenProcess.argtypes = (
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_ulong,
        )
        self._kernel32.OpenProcess.restype = ctypes.c_void_p
        self._kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        self._kernel32.CloseHandle.restype = ctypes.c_int
        self._psapi.GetProcessMemoryInfo.argtypes = (
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.c_ulong,
        )
        self._psapi.GetProcessMemoryInfo.restype = ctypes.c_int

        process_query_information = 0x0400
        process_vm_read = 0x0010
        self._handle = self._kernel32.OpenProcess(
            process_query_information | process_vm_read,
            False,
            process_id,
        )
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def peak_bytes(self) -> int:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not self._psapi.GetProcessMemoryInfo(
            self._handle,
            ctypes.byref(counters),
            counters.cb,
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)

    def close(self) -> None:
        if self._handle:
            if not self._kernel32.CloseHandle(self._handle):
                raise ctypes.WinError(ctypes.get_last_error())
            self._handle = None


def _create_csv(path: Path) -> None:
    """Write exactly 500,000 deterministic rows and 20 integer columns."""
    header = ["id", "value", "category"] + [
        f"unused_{index:02d}" for index in range(1, COLUMN_COUNT - 2)
    ]
    if len(header) != COLUMN_COUNT:
        raise RuntimeError(f"Expected {COLUMN_COUNT} columns, generated {len(header)}.")

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        for row in range(ROW_COUNT):
            values = [
                row,
                (row * 17) % 1_000_000,
                row % 11,
            ]
            values.extend(
                (row * (index + 1)) % 100_000
                for index in range(COLUMN_COUNT - 3)
            )
            writer.writerow(values)


def _script_source() -> str:
    """Return a pipeline that uses three columns and filters after selection."""
    return (
        "import pandas as pd\n"
        "df = pd.read_csv('input.csv')\n"
        "selected = df[['id', 'value', 'category']]\n"
        f"filtered = selected[selected['value'] > {VALUE_THRESHOLD}]\n"
        "filtered.to_csv('result.csv', index=False)\n"
    )


def _run_script(script_path: Path, work_dir: Path) -> tuple[float, int, bytes]:
    """Run one script in a fresh process; return seconds, peak bytes, output."""
    output_path = work_dir / "result.csv"
    if output_path.exists():
        output_path.unlink()

    started = time.perf_counter()
    process = subprocess.Popen(
        [sys.executable, str(script_path)],
        cwd=work_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        try:
            memory = _WindowsPeakWorkingSet(process.pid)
        except BaseException:
            process.kill()
            process.communicate()
            raise

        peak_bytes = 0
        while process.poll() is None:
            peak_bytes = max(peak_bytes, memory.peak_bytes())
            time.sleep(POLL_INTERVAL_SECONDS)
        stdout, stderr = process.communicate()
        peak_bytes = max(peak_bytes, memory.peak_bytes())
    finally:
        if "memory" in locals():
            memory.close()

    elapsed_seconds = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(
            f"{script_path.name} exited with code {process.returncode}.\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        )
    if not output_path.is_file():
        raise RuntimeError(f"{script_path.name} did not create result.csv.")
    return elapsed_seconds, peak_bytes, output_path.read_bytes()


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def _make_comparison_rows(
    original_times: list[float],
    optimized_times: list[float],
    original_memory: list[int],
    optimized_memory: list[int],
    output_identical: bool,
) -> list[dict[str, str]]:
    original_runtime = _median(original_times)
    optimized_runtime = _median(optimized_times)
    original_peak_mib = _median(original_memory) / MEBIBYTE
    optimized_peak_mib = _median(optimized_memory) / MEBIBYTE

    def relative_change(original: float, optimized: float) -> str:
        return f"{(optimized - original) / original * 100:+.2f}%"

    return [
        {
            "Metric": "Median runtime (seconds)",
            "Original": f"{original_runtime:.4f}",
            "Optimized": f"{optimized_runtime:.4f}",
            "Optimized vs original": relative_change(
                original_runtime,
                optimized_runtime,
            ),
        },
        {
            "Metric": "Median peak working set (MiB)",
            "Original": f"{original_peak_mib:.2f}",
            "Optimized": f"{optimized_peak_mib:.2f}",
            "Optimized vs original": relative_change(
                original_peak_mib,
                optimized_peak_mib,
            ),
        },
        {
            "Metric": "Output bytes identical",
            "Original": "Yes",
            "Optimized": "Yes" if output_identical else "No",
            "Optimized vs original": "Exact byte comparison",
        },
    ]


def _print_table(rows: list[dict[str, str]]) -> None:
    headers = ("Metric", "Original", "Optimized", "Optimized vs original")
    widths = {
        header: max(
            len(header),
            *(len(row[header]) for row in rows),
        )
        for header in headers
    }
    print(" | ".join(header.ljust(widths[header]) for header in headers))
    print("-+-".join("-" * widths[header] for header in headers))
    for row in rows:
        print(" | ".join(row[header].ljust(widths[header]) for header in headers))


def run_benchmark() -> None:
    """Generate the workload, run both versions five times, and save results."""
    with tempfile.TemporaryDirectory(prefix="pandas_pipeline_benchmark_") as folder:
        work_dir = Path(folder)
        input_csv = work_dir / "input.csv"
        original_script = work_dir / "original.py"
        optimized_script = work_dir / "optimized.py"

        _create_csv(input_csv)
        source = _script_source()
        original_script.write_text(source, encoding="utf-8")
        optimized = optimize_source(source, base_dir=work_dir)
        if not optimized.changed:
            raise RuntimeError(
                f"The benchmark script was not optimized: {optimized.reason}"
            )
        optimized_script.write_text(optimized.source, encoding="utf-8")

        original_times: list[float] = []
        optimized_times: list[float] = []
        original_memory: list[int] = []
        optimized_memory: list[int] = []
        baseline_output: bytes | None = None
        output_identical = True

        for _ in range(RUN_COUNT):
            elapsed, peak, output = _run_script(original_script, work_dir)
            original_times.append(elapsed)
            original_memory.append(peak)
            if baseline_output is None:
                baseline_output = output
            elif output != baseline_output:
                output_identical = False

        if baseline_output is None:
            raise RuntimeError("The original script did not produce benchmark output.")

        for _ in range(RUN_COUNT):
            elapsed, peak, output = _run_script(optimized_script, work_dir)
            optimized_times.append(elapsed)
            optimized_memory.append(peak)
            if output != baseline_output:
                output_identical = False

        if not output_identical:
            raise RuntimeError("Original and optimized CSV outputs are not identical.")

        rows = _make_comparison_rows(
            original_times,
            optimized_times,
            original_memory,
            optimized_memory,
            output_identical,
        )
        with RESULTS_PATH.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        print(f"Dataset: {ROW_COUNT:,} rows x {COLUMN_COUNT} columns")
        print(f"Separate process runs per version: {RUN_COUNT}")
        print("Peak memory: Windows process peak working set")
        _print_table(rows)
        print(f"Saved comparison to {RESULTS_PATH}")


if __name__ == "__main__":
    run_benchmark()
