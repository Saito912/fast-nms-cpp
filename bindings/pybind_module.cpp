#include "fast_nms/nms.hpp"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/gil.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace {

fast_nms::BackendMode default_backend_for_task(fast_nms::TaskMode task) {
    switch (task) {
        case fast_nms::TaskMode::kObb:
            return fast_nms::BackendMode::kEigen;
        case fast_nms::TaskMode::kDet:
        case fast_nms::TaskMode::kSeg:
        case fast_nms::TaskMode::kTrack:
        case fast_nms::TaskMode::kPose:
        default:
            return fast_nms::BackendMode::kScalar;
    }
}

fast_nms::BackendMode resolve_backend_mode(fast_nms::TaskMode task, const std::string& backend) {
    if (backend.empty() || backend == "auto") {
        return default_backend_for_task(task);
    }
    return fast_nms::parse_backend_mode(backend);
}

fast_nms::NmsOptions build_options(const std::string& task,
                                   const std::string& backend,
                                   float conf_thres,
                                   float iou_thres,
                                   std::optional<float> agnostic_iou_thres,
                                   const std::vector<float>& class_conf_thres,
                                   const std::vector<float>& class_iou_thres,
                                   const std::vector<int>& classes,
                                   bool agnostic,
                                   bool multi_label,
                                   std::size_t max_det,
                                   std::size_t max_nms,
                                   float max_wh,
                                   int nc,
                                   int nm,
                                   int nkpt,
                                   int ndim) {
    fast_nms::NmsOptions options;
    options.task = fast_nms::parse_task_mode(task);
    options.backend = resolve_backend_mode(options.task, backend);
    options.agnostic = agnostic;
    options.multi_label = multi_label;
    options.max_det = max_det;
    options.max_nms = max_nms;
    options.max_wh = max_wh;
    options.nc = nc;
    options.nm = nm;
    options.nkpt = nkpt;
    options.ndim = ndim;
    options.classes = classes;
    std::sort(options.classes.begin(), options.classes.end());
    options.classes.erase(std::unique(options.classes.begin(), options.classes.end()), options.classes.end());
    options.thresholds.conf_thres = conf_thres;
    options.thresholds.iou_thres = iou_thres;
    options.thresholds.agnostic_iou_thres = agnostic_iou_thres.value_or(iou_thres);
    options.thresholds.class_conf_thres = class_conf_thres;
    options.thresholds.class_iou_thres = class_iou_thres;
    return options;
}

py::list to_python_list(const std::vector<fast_nms::MatrixF>& outputs) {
    py::list result;
    for (const auto& matrix : outputs) {
        py::array_t<float> arr({static_cast<py::ssize_t>(matrix.rows), static_cast<py::ssize_t>(matrix.cols)});
        if (!matrix.values.empty()) {
            std::memcpy(arr.mutable_data(), matrix.values.data(), matrix.values.size() * sizeof(float));
        }
        result.append(std::move(arr));
    }
    return result;
}

template <typename Fn>
std::vector<fast_nms::MatrixF> run_with_optional_gil_release(bool release_gil, Fn&& fn) {
    if (release_gil) {
        py::gil_scoped_release release;
        return std::forward<Fn>(fn)();
    }
    return std::forward<Fn>(fn)();
}

}  // namespace

PYBIND11_MODULE(fast_nms_cpp, m) {
    m.doc() = "High-performance YOLO NMS kernels with task-aware backend defaults.";

    m.def(
        "non_max_suppression_v5",
        [](py::array_t<float, py::array::c_style | py::array::forcecast> prediction,
           const std::string& task,
           const std::string& backend,
           bool release_gil,
           float conf_thres,
           float iou_thres,
           std::optional<float> agnostic_iou_thres,
           const std::vector<float>& class_conf_thres,
           const std::vector<float>& class_iou_thres,
           const std::vector<int>& classes,
           bool agnostic,
           bool multi_label,
           std::size_t max_det,
           int nc,
           std::size_t max_nms,
           float max_wh) {
            const auto info = prediction.request();
            if (info.ndim != 3) {
                throw std::invalid_argument("prediction for v5 must have shape [batch, boxes, features].");
            }

            auto options = build_options(task, backend, conf_thres, iou_thres, agnostic_iou_thres, class_conf_thres,
                                         class_iou_thres, classes, agnostic, multi_label, max_det, max_nms,
                                         max_wh, nc, 0, 0, 3);

            auto outputs = run_with_optional_gil_release(release_gil, [&]() {
                return fast_nms::non_max_suppression_v5(
                    static_cast<const float*>(info.ptr),
                    static_cast<std::size_t>(info.shape[0]),
                    static_cast<std::size_t>(info.shape[1]),
                    static_cast<std::size_t>(info.shape[2]),
                    options
                );
            });
            return to_python_list(outputs);
        },
        py::arg("prediction"),
        py::arg("task") = "det",
        py::arg("backend") = "auto",
        py::arg("release_gil") = true,
        py::arg("conf_thres") = 0.25f,
        py::arg("iou_thres") = 0.45f,
        py::arg("agnostic_iou_thres") = py::none(),
        py::arg("class_conf_thres") = std::vector<float>{},
        py::arg("class_iou_thres") = std::vector<float>{},
        py::arg("classes") = std::vector<int>{},
        py::arg("agnostic") = false,
        py::arg("multi_label") = false,
        py::arg("max_det") = 300,
        py::arg("nc") = 0,
        py::arg("max_nms") = 30000,
        py::arg("max_wh") = 7680.0f
    );

    m.def(
        "non_max_suppression_v8",
        [](py::array_t<float, py::array::c_style | py::array::forcecast> prediction,
           const std::string& task,
           const std::string& backend,
           bool release_gil,
           float conf_thres,
           float iou_thres,
           std::optional<float> agnostic_iou_thres,
           const std::vector<float>& class_conf_thres,
           const std::vector<float>& class_iou_thres,
           const std::vector<int>& classes,
           bool agnostic,
           bool multi_label,
           std::size_t max_det,
           int nc,
           std::size_t max_nms,
           float max_wh) {
            const auto info = prediction.request();
            if (info.ndim != 3) {
                throw std::invalid_argument("prediction for v8 must have shape [batch, features, boxes].");
            }

            auto options = build_options(task, backend, conf_thres, iou_thres, agnostic_iou_thres, class_conf_thres,
                                         class_iou_thres, classes, agnostic, multi_label, max_det, max_nms,
                                         max_wh, nc, 0, 0, 3);

            auto outputs = run_with_optional_gil_release(release_gil, [&]() {
                return fast_nms::non_max_suppression_v8(
                    static_cast<const float*>(info.ptr),
                    static_cast<std::size_t>(info.shape[0]),
                    static_cast<std::size_t>(info.shape[1]),
                    static_cast<std::size_t>(info.shape[2]),
                    options
                );
            });
            return to_python_list(outputs);
        },
        py::arg("prediction"),
        py::arg("task") = "det",
        py::arg("backend") = "auto",
        py::arg("release_gil") = true,
        py::arg("conf_thres") = 0.25f,
        py::arg("iou_thres") = 0.45f,
        py::arg("agnostic_iou_thres") = py::none(),
        py::arg("class_conf_thres") = std::vector<float>{},
        py::arg("class_iou_thres") = std::vector<float>{},
        py::arg("classes") = std::vector<int>{},
        py::arg("agnostic") = false,
        py::arg("multi_label") = false,
        py::arg("max_det") = 300,
        py::arg("nc") = 0,
        py::arg("max_nms") = 30000,
        py::arg("max_wh") = 7680.0f
    );

    m.def(
        "non_max_suppression_end2end",
        [](py::array_t<float, py::array::c_style | py::array::forcecast> prediction,
           const std::string& task,
           bool release_gil,
           float conf_thres,
           const std::vector<float>& class_conf_thres,
           const std::vector<int>& classes,
           std::size_t max_det,
           int nm,
           int nkpt,
           int ndim) {
            const auto info = prediction.request();
            if (info.ndim != 2 && info.ndim != 3) {
                throw std::invalid_argument("prediction for end2end must have shape [boxes, features] or [batch, boxes, features].");
            }

            const std::size_t batch = info.ndim == 2 ? 1 : static_cast<std::size_t>(info.shape[0]);
            const std::size_t boxes = info.ndim == 2 ? static_cast<std::size_t>(info.shape[0])
                                                     : static_cast<std::size_t>(info.shape[1]);
            const std::size_t features = info.ndim == 2 ? static_cast<std::size_t>(info.shape[1])
                                                        : static_cast<std::size_t>(info.shape[2]);

            auto options = build_options(task, "scalar", conf_thres, 0.45f, std::nullopt, class_conf_thres, {},
                                         classes, false, false, max_det, max_det, 7680.0f, 0, nm, nkpt, ndim);

            auto outputs = run_with_optional_gil_release(release_gil, [&]() {
                return fast_nms::non_max_suppression_end2end(
                    static_cast<const float*>(info.ptr),
                    batch,
                    boxes,
                    features,
                    options
                );
            });
            return to_python_list(outputs);
        },
        py::arg("prediction"),
        py::arg("task") = "det",
        py::arg("release_gil") = true,
        py::arg("conf_thres") = 0.25f,
        py::arg("class_conf_thres") = std::vector<float>{},
        py::arg("classes") = std::vector<int>{},
        py::arg("max_det") = 300,
        py::arg("nm") = 0,
        py::arg("nkpt") = 0,
        py::arg("ndim") = 3
    );
}
