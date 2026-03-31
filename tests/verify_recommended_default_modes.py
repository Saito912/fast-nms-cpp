from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


RECOMMENDED_BACKEND = {
    "det": "scalar",
    "seg": "scalar",
    "obb": "eigen",
}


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


def make_v5_det(rng: np.random.Generator) -> np.ndarray:
    pred = rng.random((2, 48, 8), dtype=np.float32)
    pred[..., 2:4] = pred[..., 2:4] * 0.6 + 0.05
    return pred


def make_v5_seg(rng: np.random.Generator) -> np.ndarray:
    pred = rng.random((2, 32, 11), dtype=np.float32)
    pred[..., 2:4] = pred[..., 2:4] * 0.5 + 0.05
    return pred


def make_v8_det(rng: np.random.Generator) -> np.ndarray:
    pred = rng.random((2, 7, 64), dtype=np.float32)
    pred[:, 2:4, :] = pred[:, 2:4, :] * 0.5 + 0.05
    return pred


def make_v8_seg(rng: np.random.Generator) -> np.ndarray:
    pred = rng.random((2, 9, 40), dtype=np.float32)
    pred[:, 2:4, :] = pred[:, 2:4, :] * 0.5 + 0.05
    return pred


def make_v8_obb(rng: np.random.Generator) -> np.ndarray:
    pred = rng.random((2, 8, 36), dtype=np.float32)
    pred[:, 2:4, :] = pred[:, 2:4, :] * 0.5 + 0.05
    pred[:, -1, :] = (pred[:, -1, :] - 0.5) * np.pi
    return pred


def test_v5_modes(fast_nms_cpp, baseline):
    rng = np.random.default_rng(7)

    pred_det = make_v5_det(rng)
    py_det = baseline.non_max_suppression_v5(pred_det.copy(), task="det", conf_thres=0.25, iou_thres=0.45)
    default_det = fast_nms_cpp.non_max_suppression_v5(pred_det, task="det", conf_thres=0.25, iou_thres=0.45)
    explicit_det = fast_nms_cpp.non_max_suppression_v5(
        pred_det,
        task="det",
        backend=RECOMMENDED_BACKEND["det"],
        release_gil=True,
        conf_thres=0.25,
        iou_thres=0.45,
    )
    assert_list_allclose(default_det, py_det)
    assert_list_allclose(default_det, explicit_det)

    pred_seg = make_v5_seg(rng)
    py_seg = baseline.non_max_suppression_v5(pred_seg.copy(), task="seg", conf_thres=0.2, iou_thres=0.45, nc=3)
    default_seg = fast_nms_cpp.non_max_suppression_v5(pred_seg, task="seg", conf_thres=0.2, iou_thres=0.45, nc=3)
    explicit_seg = fast_nms_cpp.non_max_suppression_v5(
        pred_seg,
        task="seg",
        backend=RECOMMENDED_BACKEND["seg"],
        release_gil=True,
        conf_thres=0.2,
        iou_thres=0.45,
        nc=3,
    )
    assert_list_allclose(default_seg, py_seg)
    assert_list_allclose(default_seg, explicit_seg)


def test_v8_modes(fast_nms_cpp, baseline):
    rng = np.random.default_rng(11)

    pred_det = make_v8_det(rng)
    py_det = baseline.non_max_suppression_v8(pred_det.copy(), task="det", conf_thres=0.25, iou_thres=0.45)
    default_det = fast_nms_cpp.non_max_suppression_v8(pred_det, task="det", conf_thres=0.25, iou_thres=0.45)
    explicit_det = fast_nms_cpp.non_max_suppression_v8(
        pred_det,
        task="det",
        backend=RECOMMENDED_BACKEND["det"],
        release_gil=True,
        conf_thres=0.25,
        iou_thres=0.45,
    )
    assert_list_allclose(default_det, py_det)
    assert_list_allclose(default_det, explicit_det)

    pred_seg = make_v8_seg(rng)
    py_seg = baseline.non_max_suppression_v8(pred_seg.copy(), task="seg", conf_thres=0.25, iou_thres=0.45, nc=3)
    default_seg = fast_nms_cpp.non_max_suppression_v8(pred_seg, task="seg", conf_thres=0.25, iou_thres=0.45, nc=3)
    explicit_seg = fast_nms_cpp.non_max_suppression_v8(
        pred_seg,
        task="seg",
        backend=RECOMMENDED_BACKEND["seg"],
        release_gil=True,
        conf_thres=0.25,
        iou_thres=0.45,
        nc=3,
    )
    assert_list_allclose(default_seg, py_seg)
    assert_list_allclose(default_seg, explicit_seg)

    pred_obb = make_v8_obb(rng)
    py_obb = baseline.non_max_suppression_v8(pred_obb.copy(), task="obb", conf_thres=0.25, iou_thres=0.45, nc=3)
    default_obb = fast_nms_cpp.non_max_suppression_v8(pred_obb, task="obb", conf_thres=0.25, iou_thres=0.45, nc=3)
    explicit_obb = fast_nms_cpp.non_max_suppression_v8(
        pred_obb,
        task="obb",
        backend=RECOMMENDED_BACKEND["obb"],
        release_gil=True,
        conf_thres=0.25,
        iou_thres=0.45,
        nc=3,
    )
    assert_list_allclose(default_obb, py_obb, atol=1e-4, rtol=1e-4)
    assert_list_allclose(default_obb, explicit_obb, atol=1e-4, rtol=1e-4)


def main():
    import fast_nms_cpp

    baseline = load_box_module()
    test_v5_modes(fast_nms_cpp, baseline)
    test_v8_modes(fast_nms_cpp, baseline)
    print("Generated-data tests passed for recommended default modes: det/seg -> scalar + release_gil=True, obb -> eigen + release_gil=True.")


if __name__ == "__main__":
    main()
