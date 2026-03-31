from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


BACKENDS = ("scalar", "eigen")
RELEASE_GIL_OPTIONS = (False, True)


def load_box_module():
    spec = importlib.util.spec_from_file_location("box_baseline", ROOT / "box.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def assert_list_allclose(lhs, rhs, atol=1e-5, rtol=1e-5):
    assert len(lhs) == len(rhs)
    for index, (a, b) in enumerate(zip(lhs, rhs)):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        assert a.shape == b.shape, f"shape mismatch at batch {index}: {a.shape} != {b.shape}"
        np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)


def call_v5(fast_nms_cpp, prediction, *, task, nc, backend, release_gil, conf_thres=0.25, iou_thres=0.45):
    return fast_nms_cpp.non_max_suppression_v5(
        prediction,
        task=task,
        backend=backend,
        release_gil=release_gil,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        nc=nc,
    )


def call_v8(fast_nms_cpp, prediction, *, task, nc, backend, release_gil, conf_thres=0.25, iou_thres=0.45):
    return fast_nms_cpp.non_max_suppression_v8(
        prediction,
        task=task,
        backend=backend,
        release_gil=release_gil,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        nc=nc,
    )


def test_python_parity(fast_nms_cpp, baseline):
    rng = np.random.default_rng(0)

    pred_v5_det = rng.random((2, 48, 8), dtype=np.float32)
    pred_v5_det[..., 2:4] = pred_v5_det[..., 2:4] * 0.6 + 0.05
    out_py = baseline.non_max_suppression_v5(pred_v5_det.copy(), task="det", conf_thres=0.25, iou_thres=0.45)
    for backend in BACKENDS:
        for release_gil in RELEASE_GIL_OPTIONS:
            out_cpp = call_v5(fast_nms_cpp, pred_v5_det, task="det", nc=0, backend=backend, release_gil=release_gil)
            assert_list_allclose(out_cpp, out_py)

    pred_v5_seg = rng.random((2, 32, 11), dtype=np.float32)
    pred_v5_seg[..., 2:4] = pred_v5_seg[..., 2:4] * 0.5 + 0.05
    out_py = baseline.non_max_suppression_v5(pred_v5_seg.copy(), task="seg", conf_thres=0.2, iou_thres=0.45, nc=3)
    for backend in BACKENDS:
        for release_gil in RELEASE_GIL_OPTIONS:
            out_cpp = call_v5(fast_nms_cpp, pred_v5_seg, task="seg", nc=3, backend=backend, release_gil=release_gil, conf_thres=0.2)
            assert_list_allclose(out_cpp, out_py)

    pred_v8_det = rng.random((2, 7, 64), dtype=np.float32)
    pred_v8_det[:, 2:4, :] = pred_v8_det[:, 2:4, :] * 0.5 + 0.05
    out_py = baseline.non_max_suppression_v8(pred_v8_det.copy(), task="det", conf_thres=0.25, iou_thres=0.45)
    for backend in BACKENDS:
        for release_gil in RELEASE_GIL_OPTIONS:
            out_cpp = call_v8(fast_nms_cpp, pred_v8_det, task="det", nc=0, backend=backend, release_gil=release_gil)
            assert_list_allclose(out_cpp, out_py)

    pred_v8_seg = rng.random((2, 9, 40), dtype=np.float32)
    pred_v8_seg[:, 2:4, :] = pred_v8_seg[:, 2:4, :] * 0.5 + 0.05
    out_py = baseline.non_max_suppression_v8(pred_v8_seg.copy(), task="seg", conf_thres=0.25, iou_thres=0.45, nc=3)
    for backend in BACKENDS:
        for release_gil in RELEASE_GIL_OPTIONS:
            out_cpp = call_v8(fast_nms_cpp, pred_v8_seg, task="seg", nc=3, backend=backend, release_gil=release_gil)
            assert_list_allclose(out_cpp, out_py)

    pred_v8_obb = rng.random((2, 8, 36), dtype=np.float32)
    pred_v8_obb[:, 2:4, :] = pred_v8_obb[:, 2:4, :] * 0.5 + 0.05
    pred_v8_obb[:, -1, :] = (pred_v8_obb[:, -1, :] - 0.5) * np.pi
    out_py = baseline.non_max_suppression_v8(pred_v8_obb.copy(), task="obb", conf_thres=0.25, iou_thres=0.45, nc=3)
    for backend in BACKENDS:
        for release_gil in RELEASE_GIL_OPTIONS:
            out_cpp = call_v8(fast_nms_cpp, pred_v8_obb, task="obb", nc=3, backend=backend, release_gil=release_gil)
            assert_list_allclose(out_cpp, out_py, atol=1e-4, rtol=1e-4)

    pred_end = rng.random((2, 30, 6), dtype=np.float32)
    pred_end[..., 5] = rng.integers(0, 3, size=pred_end[..., 5].shape)
    out_py = baseline.non_max_suppression_end2end(pred_end.copy(), task="det", conf_thres=0.25)
    for release_gil in RELEASE_GIL_OPTIONS:
        out_cpp = fast_nms_cpp.non_max_suppression_end2end(pred_end, task="det", release_gil=release_gil, conf_thres=0.25)
        assert_list_allclose(out_cpp, out_py)


def test_class_thresholds_and_agnostic(fast_nms_cpp):
    pred = np.zeros((1, 6, 4), dtype=np.float32)

    pred[0, 0:4, 0] = [0.50, 0.50, 0.40, 0.40]
    pred[0, 4:6, 0] = [0.60, 0.05]

    pred[0, 0:4, 1] = [0.52, 0.52, 0.40, 0.40]
    pred[0, 4:6, 1] = [0.50, 0.05]

    pred[0, 0:4, 2] = [0.50, 0.50, 0.40, 0.40]
    pred[0, 4:6, 2] = [0.10, 0.95]

    pred[0, 0:4, 3] = [0.15, 0.15, 0.15, 0.15]
    pred[0, 4:6, 3] = [0.10, 0.40]

    expected_class_order = np.array([1, 0, 1], dtype=np.int32)
    expected_agnostic_order = np.array([1, 1], dtype=np.int32)

    for backend in BACKENDS:
        for release_gil in RELEASE_GIL_OPTIONS:
            class_aware = fast_nms_cpp.non_max_suppression_v8(
                pred,
                task="det",
                backend=backend,
                release_gil=release_gil,
                conf_thres=0.2,
                iou_thres=0.5,
                class_conf_thres=[0.55, 0.35],
                class_iou_thres=[0.5, 0.5],
                agnostic=False,
            )[0]
            assert class_aware.shape == (3, 6)
            np.testing.assert_array_equal(class_aware[:, 5].astype(np.int32), expected_class_order)

            agnostic = fast_nms_cpp.non_max_suppression_v8(
                pred,
                task="det",
                backend=backend,
                release_gil=release_gil,
                conf_thres=0.2,
                iou_thres=0.5,
                agnostic_iou_thres=0.3,
                class_conf_thres=[0.55, 0.35],
                agnostic=True,
            )[0]
            assert agnostic.shape == (2, 6)
            np.testing.assert_array_equal(agnostic[:, 5].astype(np.int32), expected_agnostic_order)


def main():
    import fast_nms_cpp

    baseline = load_box_module()
    test_python_parity(fast_nms_cpp, baseline)
    test_class_thresholds_and_agnostic(fast_nms_cpp)
    print("All scalar/eigen C++ outputs match the Python baseline for both GIL modes and the custom threshold smoke tests.")


if __name__ == "__main__":
    main()
