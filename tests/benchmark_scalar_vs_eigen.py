from __future__ import annotations

import argparse
import ctypes
import gc
import json
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fast_nms_cpp


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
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
        ("PrivateUsage", ctypes.c_size_t),
    ]


kernel32 = ctypes.windll.kernel32
psapi = ctypes.windll.psapi
kernel32.GetCurrentProcess.restype = ctypes.c_void_p
psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), ctypes.c_ulong]
psapi.GetProcessMemoryInfo.restype = ctypes.c_int


@dataclass
class BenchResult:
    mean_ms: float
    median_ms: float
    p95_ms: float
    peak_ws_mb: float


def working_set_mb() -> float:
    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    if not ok:
        raise RuntimeError("GetProcessMemoryInfo failed")
    return counters.WorkingSetSize / (1024.0 * 1024.0)


def bench_call(fn, iterations: int, warmup: int) -> BenchResult:
    for _ in range(warmup):
        fn()
    gc.collect()
    peak_ws = working_set_mb()
    times = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        fn()
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        times.append(elapsed_ms)
        peak_ws = max(peak_ws, working_set_mb())
    return BenchResult(
        mean_ms=statistics.mean(times),
        median_ms=statistics.median(times),
        p95_ms=float(np.percentile(times, 95)),
        peak_ws_mb=peak_ws,
    )


def make_v8_det(rng: np.random.Generator, boxes: int = 8400, nc: int = 80) -> np.ndarray:
    pred = np.zeros((1, 4 + nc, boxes), dtype=np.float32)
    pred[:, 0:2, :] = rng.random((1, 2, boxes), dtype=np.float32)
    pred[:, 2:4, :] = rng.random((1, 2, boxes), dtype=np.float32) * 0.25 + 0.02
    cls = rng.beta(0.4, 10.0, size=(1, nc, boxes)).astype(np.float32)
    hot = rng.choice(boxes, size=max(1, boxes // 8), replace=False)
    cls[0, rng.integers(0, nc, size=hot.shape[0]), hot] = rng.uniform(0.45, 0.95, size=hot.shape[0]).astype(np.float32)
    pred[:, 4:, :] = cls
    return pred


def make_v8_seg(rng: np.random.Generator, boxes: int = 8400, nc: int = 80, nm: int = 32) -> np.ndarray:
    pred = np.zeros((1, 4 + nc + nm, boxes), dtype=np.float32)
    pred[:, 0:2, :] = rng.random((1, 2, boxes), dtype=np.float32)
    pred[:, 2:4, :] = rng.random((1, 2, boxes), dtype=np.float32) * 0.25 + 0.02
    cls = rng.beta(0.45, 9.0, size=(1, nc, boxes)).astype(np.float32)
    hot = rng.choice(boxes, size=max(1, boxes // 7), replace=False)
    cls[0, rng.integers(0, nc, size=hot.shape[0]), hot] = rng.uniform(0.45, 0.95, size=hot.shape[0]).astype(np.float32)
    pred[:, 4 : 4 + nc, :] = cls
    pred[:, 4 + nc :, :] = rng.normal(0.0, 0.5, size=(1, nm, boxes)).astype(np.float32)
    return pred


def make_v8_obb(rng: np.random.Generator, boxes: int = 3000, nc: int = 15) -> np.ndarray:
    pred = np.zeros((1, 4 + nc + 1, boxes), dtype=np.float32)
    pred[:, 0:2, :] = rng.random((1, 2, boxes), dtype=np.float32)
    pred[:, 2:4, :] = rng.random((1, 2, boxes), dtype=np.float32) * 0.25 + 0.02
    cls = rng.beta(0.55, 8.5, size=(1, nc, boxes)).astype(np.float32)
    hot = rng.choice(boxes, size=max(1, boxes // 6), replace=False)
    cls[0, rng.integers(0, nc, size=hot.shape[0]), hot] = rng.uniform(0.45, 0.95, size=hot.shape[0]).astype(np.float32)
    pred[:, 4 : 4 + nc, :] = cls
    pred[:, -1, :] = rng.uniform(-np.pi / 2, np.pi / 2, size=(1, boxes)).astype(np.float32)
    return pred


def make_case(case_name: str):
    rng = np.random.default_rng(20260331)
    if case_name == "v8_det_8400":
        return make_v8_det(rng), dict(task="det", nc=0, iterations=25, warmup=5)
    if case_name == "v8_seg_8400_nm32":
        return make_v8_seg(rng), dict(task="seg", nc=80, iterations=20, warmup=4)
    if case_name == "v8_obb_3000":
        return make_v8_obb(rng), dict(task="obb", nc=15, iterations=12, warmup=3)
    raise ValueError(case_name)


def run_case(case_name: str, backend: str) -> BenchResult:
    prediction, cfg = make_case(case_name)
    kwargs = dict(task=cfg["task"], conf_thres=0.25, iou_thres=0.45, nc=cfg["nc"], max_det=300, max_nms=30000)

    scalar_out = fast_nms_cpp.non_max_suppression_v8(prediction, backend="scalar", **kwargs)
    backend_out = fast_nms_cpp.non_max_suppression_v8(prediction, backend=backend, **kwargs)
    for a, b in zip(scalar_out, backend_out):
        np.testing.assert_allclose(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32), atol=1e-4, rtol=1e-4)

    return bench_call(lambda: fast_nms_cpp.non_max_suppression_v8(prediction, backend=backend, **kwargs), cfg["iterations"], cfg["warmup"])


def run_subprocess(case_name: str, backend: str) -> BenchResult:
    output = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "--case", case_name, "--backend", backend], text=True)
    return BenchResult(**json.loads(output))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=str)
    parser.add_argument("--backend", type=str, choices=["scalar", "eigen"])
    args = parser.parse_args()

    if args.case and args.backend:
        print(json.dumps(asdict(run_case(args.case, args.backend))))
        return

    cases = ["v8_det_8400", "v8_seg_8400_nm32", "v8_obb_3000"]
    for case_name in cases:
        scalar = run_subprocess(case_name, "scalar")
        eigen = run_subprocess(case_name, "eigen")
        speedup = scalar.mean_ms / eigen.mean_ms
        print(f"\n[{case_name}]")
        print(f"scalar: mean={scalar.mean_ms:.3f} ms  median={scalar.median_ms:.3f} ms  p95={scalar.p95_ms:.3f} ms  peak_ws={scalar.peak_ws_mb:.1f} MB")
        print(f"eigen : mean={eigen.mean_ms:.3f} ms  median={eigen.median_ms:.3f} ms  p95={eigen.p95_ms:.3f} ms  peak_ws={eigen.peak_ws_mb:.1f} MB")
        print(f"speedup(scalar/eigen) = {speedup:.3f}x")


if __name__ == "__main__":
    main()
