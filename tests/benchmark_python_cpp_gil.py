from __future__ import annotations

import os

# Keep nested BLAS/OpenMP threads from polluting Python thread scaling measurements.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESOURCE_ROOT = ROOT / "tests" / "nms_test_resource"
META_PATH = RESOURCE_ROOT / "meta.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fast_nms_cpp


THREADS = min(4, os.cpu_count() or 4)


@dataclass(frozen=True)
class CaseConfig:
    name: str
    model_name: str
    version: str
    task: str
    preferred_backend: str
    nc: int
    resource_dir: Path
    frame_count: int


@dataclass
class SerialResult:
    mean_ms: float
    median_ms: float
    p95_ms: float


@dataclass
class ThreadResult:
    total_ms: float
    qps: float


@dataclass
class ConsistencyResult:
    frames: int
    mismatches: int
    max_abs_diff: float


@dataclass
class CombinedReport:
    consistency: dict[str, ConsistencyResult]
    serial: dict[str, SerialResult]
    threaded: dict[str, dict[int, ThreadResult]]


def load_box_module():
    spec = importlib.util.spec_from_file_location("box_baseline", ROOT / "box.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


BOX = load_box_module()


def build_cases() -> dict[str, CaseConfig]:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    cases: dict[str, CaseConfig] = {}
    for model_name, model_meta in meta["models"].items():
        output_shape = model_meta["outputs"][0]["shape"]
        if output_shape[1] > output_shape[2]:
            version = "v5"
            nc = output_shape[2] - 5
        else:
            version = "v8"
            nc = output_shape[1] - 4
        case = CaseConfig(
            name=model_name,
            model_name=model_name,
            version=version,
            task="det",
            preferred_backend="scalar",
            nc=nc,
            resource_dir=RESOURCE_ROOT / model_name,
            frame_count=int(meta["processed_frames"]),
        )
        cases[case.name] = case
    return cases


CASES = build_cases()


def load_inputs(case: CaseConfig) -> list[np.ndarray]:
    paths = sorted(case.resource_dir.glob("frame_*.npz"))
    inputs = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            inputs.append(np.array(data["output0"], copy=True))
    return inputs


def outputs_close(lhs, rhs, *, atol=1e-4, rtol=1e-4) -> float:
    assert len(lhs) == len(rhs)
    max_abs_diff = 0.0
    for a, b in zip(lhs, rhs):
        arr_a = np.asarray(a, dtype=np.float32)
        arr_b = np.asarray(b, dtype=np.float32)
        if arr_a.size or arr_b.size:
            max_abs_diff = max(max_abs_diff, float(np.max(np.abs(arr_a - arr_b))))
        np.testing.assert_allclose(arr_a, arr_b, atol=atol, rtol=rtol)
    return max_abs_diff


def make_runner(case: CaseConfig, impl: str) -> Callable[[np.ndarray], list[np.ndarray]]:
    common = dict(task=case.task, conf_thres=0.25, iou_thres=0.45, nc=case.nc, max_det=300, max_nms=30000)

    if case.version == "v5":
        if impl == "pure_python":
            return lambda prediction: BOX.non_max_suppression_v5(prediction, **common)
        if impl == "cpp_hold_gil":
            return lambda prediction: fast_nms_cpp.non_max_suppression_v5(
                prediction,
                backend=case.preferred_backend,
                release_gil=False,
                **common,
            )
        if impl == "cpp_release_gil":
            return lambda prediction: fast_nms_cpp.non_max_suppression_v5(
                prediction,
                backend=case.preferred_backend,
                release_gil=True,
                **common,
            )

    if case.version == "v8":
        if impl == "pure_python":
            return lambda prediction: BOX.non_max_suppression_v8(prediction, **common)
        if impl == "cpp_hold_gil":
            return lambda prediction: fast_nms_cpp.non_max_suppression_v8(
                prediction,
                backend=case.preferred_backend,
                release_gil=False,
                **common,
            )
        if impl == "cpp_release_gil":
            return lambda prediction: fast_nms_cpp.non_max_suppression_v8(
                prediction,
                backend=case.preferred_backend,
                release_gil=True,
                **common,
            )

    raise ValueError(f"Unsupported impl={impl} for version={case.version}")


def bench_serial(case: CaseConfig, impl: str) -> SerialResult:
    runner = make_runner(case, impl)
    inputs = load_inputs(case)
    times = []
    for prediction in inputs:
        start = time.perf_counter_ns()
        runner(prediction)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return SerialResult(
        mean_ms=statistics.mean(times),
        median_ms=statistics.median(times),
        p95_ms=float(np.percentile(times, 95)),
    )


def bench_threaded(case: CaseConfig, impl: str, threads: int) -> ThreadResult:
    runner = make_runner(case, impl)
    inputs = load_inputs(case)
    start = time.perf_counter_ns()
    with ThreadPoolExecutor(max_workers=threads) as executor:
        list(executor.map(runner, inputs))
    total_ms = (time.perf_counter_ns() - start) / 1e6
    return ThreadResult(total_ms=total_ms, qps=len(inputs) / (total_ms / 1000.0))


def check_consistency(case: CaseConfig, impl: str) -> ConsistencyResult:
    baseline_runner = make_runner(case, "pure_python")
    actual_runner = make_runner(case, impl)
    inputs = load_inputs(case)
    mismatches = 0
    max_abs_diff = 0.0
    for prediction in inputs:
        baseline = baseline_runner(prediction.copy())
        actual = actual_runner(prediction.copy())
        try:
            max_abs_diff = max(max_abs_diff, outputs_close(actual, baseline))
        except AssertionError:
            mismatches += 1
    return ConsistencyResult(frames=len(inputs), mismatches=mismatches, max_abs_diff=max_abs_diff)


def run_subprocess(mode: str, case_name: str, impl: str, threads: int | None = None):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--mode", mode, "--case", case_name, "--impl", impl]
    if threads is not None:
        cmd.extend(["--threads", str(threads)])
    output = subprocess.check_output(cmd, text=True)
    return json.loads(output)


def print_case_report(case: CaseConfig) -> None:
    consistency = {}
    serial_rows = {}
    threaded_rows = {}
    for impl in ("cpp_hold_gil", "cpp_release_gil"):
        consistency[impl] = run_subprocess("consistency", case.name, impl)
    for impl in ("pure_python", "cpp_hold_gil", "cpp_release_gil"):
        serial_rows[impl] = run_subprocess("serial", case.name, impl)
        threaded_rows[(impl, 1)] = run_subprocess("threaded", case.name, impl, 1)
        threaded_rows[(impl, THREADS)] = run_subprocess("threaded", case.name, impl, THREADS)

    print(
        f"\n[{case.name}] version={case.version} task={case.task} frames={case.frame_count} "
        f"preferred_backend={case.preferred_backend} threads={THREADS}"
    )
    print("Consistency vs pure_python:")
    for impl in ("cpp_hold_gil", "cpp_release_gil"):
        row = consistency[impl]
        print(
            f"  {impl:<16} frames={row['frames']}  mismatches={row['mismatches']}  max_abs_diff={row['max_abs_diff']:.6g}"
        )

    print("Single-thread latency over real frames:")
    for impl in ("pure_python", "cpp_hold_gil", "cpp_release_gil"):
        row = serial_rows[impl]
        print(
            f"  {impl:<16} mean={row['mean_ms']:.3f} ms  median={row['median_ms']:.3f} ms  p95={row['p95_ms']:.3f} ms"
        )

    print("Threaded throughput over real frames:")
    for impl in ("pure_python", "cpp_hold_gil", "cpp_release_gil"):
        one = threaded_rows[(impl, 1)]
        many = threaded_rows[(impl, THREADS)]
        speedup = one["total_ms"] / many["total_ms"]
        print(
            f"  {impl:<16} 1t={one['total_ms']:.3f} ms  {THREADS}t={many['total_ms']:.3f} ms  "
            f"speedup={speedup:.3f}x  qps@{THREADS}t={many['qps']:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["serial", "threaded", "consistency"])
    parser.add_argument("--case", choices=sorted(CASES))
    parser.add_argument("--impl", choices=["pure_python", "cpp_hold_gil", "cpp_release_gil"])
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()

    if args.mode:
        case = CASES[args.case]
        if args.mode == "serial":
            print(json.dumps(asdict(bench_serial(case, args.impl))))
            return
        if args.mode == "threaded":
            print(json.dumps(asdict(bench_threaded(case, args.impl, args.threads))))
            return
        print(json.dumps(asdict(check_consistency(case, args.impl))))
        return

    print(f"Benchmark note: OMP/MKL/OpenBLAS threads forced to 1, Python worker threads={THREADS}.")
    print(f"Resource root: {RESOURCE_ROOT}")
    for case in CASES.values():
        print_case_report(case)


if __name__ == "__main__":
    main()
