#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace fast_nms {

enum class TaskMode {
    kDet,
    kSeg,
    kObb,
    kTrack,
    kPose
};

enum class BackendMode {
    kScalar,
    kEigen
};

struct ThresholdConfig {
    float conf_thres = 0.25f;
    float iou_thres = 0.45f;
    float agnostic_iou_thres = 0.45f;
    std::vector<float> class_conf_thres;
    std::vector<float> class_iou_thres;
};

struct NmsOptions {
    TaskMode task = TaskMode::kDet;
    BackendMode backend = BackendMode::kScalar;
    bool agnostic = false;
    bool multi_label = false;
    std::size_t max_det = 300;
    std::size_t max_nms = 30000;
    float max_wh = 7680.0f;
    int nc = 0;
    int nm = 0;
    int nkpt = 0;
    int ndim = 3;
    std::vector<int> classes;
    ThresholdConfig thresholds;
};

struct MatrixF {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<float> values;
};

TaskMode parse_task_mode(const std::string& task);
BackendMode parse_backend_mode(const std::string& backend);

std::vector<MatrixF> non_max_suppression_v5(
    const float* prediction,
    std::size_t batch_size,
    std::size_t num_boxes,
    std::size_t num_features,
    const NmsOptions& options
);

std::vector<MatrixF> non_max_suppression_v8(
    const float* prediction,
    std::size_t batch_size,
    std::size_t num_features,
    std::size_t num_boxes,
    const NmsOptions& options
);

std::vector<MatrixF> non_max_suppression_end2end(
    const float* prediction,
    std::size_t batch_size,
    std::size_t num_boxes,
    std::size_t num_features,
    const NmsOptions& options
);

}  // namespace fast_nms
