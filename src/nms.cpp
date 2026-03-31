#include "fast_nms/nms.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

namespace fast_nms {
namespace {

struct Candidate {
    std::size_t row_index = 0;
    std::size_t order = 0;
    int cls = 0;
    float score = 0.0f;
    std::array<float, 4> box{};
    float angle = 0.0f;
    float area = 0.0f;
};

struct ProjectedImage {
    std::size_t cols = 0;
    std::vector<float> rows;
    std::vector<Candidate> candidates;
};

struct V5TensorView {
    const float* data = nullptr;
    std::size_t batch_size = 0;
    std::size_t num_boxes = 0;
    std::size_t num_features = 0;

    const float* row(std::size_t b, std::size_t box) const {
        return data + ((b * num_boxes + box) * num_features);
    }
};

struct V8TensorView {
    const float* data = nullptr;
    std::size_t batch_size = 0;
    std::size_t num_features = 0;
    std::size_t num_boxes = 0;

    float at(std::size_t b, std::size_t feature, std::size_t box) const {
        return data[(b * num_features + feature) * num_boxes + box];
    }
};

struct End2EndTensorView {
    const float* data = nullptr;
    std::size_t batch_size = 0;
    std::size_t num_boxes = 0;
    std::size_t num_features = 0;

    const float* row(std::size_t b, std::size_t box) const {
        return data + ((b * num_boxes + box) * num_features);
    }
};

float clamp01(float value, const char* name) {
    if (value < 0.0f || value > 1.0f) {
        throw std::invalid_argument(std::string(name) + " must be within [0, 1].");
    }
    return value;
}

float class_conf_threshold(const ThresholdConfig& cfg, int cls) {
    if (cls >= 0 && static_cast<std::size_t>(cls) < cfg.class_conf_thres.size()) {
        return cfg.class_conf_thres[static_cast<std::size_t>(cls)];
    }
    return cfg.conf_thres;
}

float class_iou_threshold(const NmsOptions& options, int cls) {
    if (options.agnostic) {
        return options.thresholds.agnostic_iou_thres;
    }
    if (cls >= 0 && static_cast<std::size_t>(cls) < options.thresholds.class_iou_thres.size()) {
        return options.thresholds.class_iou_thres[static_cast<std::size_t>(cls)];
    }
    return options.thresholds.iou_thres;
}

float minimum_conf_threshold(const ThresholdConfig& cfg) {
    float value = cfg.conf_thres;
    for (float cls_conf : cfg.class_conf_thres) {
        value = std::min(value, cls_conf);
    }
    return value;
}

bool class_allowed(const std::vector<int>& classes, int cls) {
    if (classes.empty()) {
        return true;
    }
    return std::binary_search(classes.begin(), classes.end(), cls);
}

std::array<float, 4> xywh_to_xyxy(float x, float y, float w, float h) {
    return {x - w * 0.5f, y - h * 0.5f, x + w * 0.5f, y + h * 0.5f};
}

float axis_aligned_area(const std::array<float, 4>& box) {
    const float width = std::max(0.0f, box[2] - box[0]);
    const float height = std::max(0.0f, box[3] - box[1]);
    return width * height;
}

float axis_aligned_iou(const Candidate& lhs, const Candidate& rhs) {
    const float inter_x1 = std::max(lhs.box[0], rhs.box[0]);
    const float inter_y1 = std::max(lhs.box[1], rhs.box[1]);
    const float inter_x2 = std::min(lhs.box[2], rhs.box[2]);
    const float inter_y2 = std::min(lhs.box[3], rhs.box[3]);
    const float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    const float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    const float inter = inter_w * inter_h;
    const float denom = lhs.area + rhs.area - inter;
    if (denom <= 0.0f) {
        return 0.0f;
    }
    return inter / denom;
}

void covariance_terms(const Candidate& box, double& a, double& b, double& c) {
    const double w2 = static_cast<double>(box.box[2]) * static_cast<double>(box.box[2]) / 12.0;
    const double h2 = static_cast<double>(box.box[3]) * static_cast<double>(box.box[3]) / 12.0;
    const double cos_theta = std::cos(static_cast<double>(box.angle));
    const double sin_theta = std::sin(static_cast<double>(box.angle));
    a = w2 * cos_theta * cos_theta + h2 * sin_theta * sin_theta;
    b = w2 * sin_theta * sin_theta + h2 * cos_theta * cos_theta;
    c = (w2 - h2) * cos_theta * sin_theta;
}

float rotated_prob_iou(const Candidate& lhs, const Candidate& rhs) {
    constexpr double eps = 1e-7;
    double a1 = 0.0;
    double b1 = 0.0;
    double c1 = 0.0;
    double a2 = 0.0;
    double b2 = 0.0;
    double c2 = 0.0;
    covariance_terms(lhs, a1, b1, c1);
    covariance_terms(rhs, a2, b2, c2);

    const double x1 = static_cast<double>(lhs.box[0]);
    const double y1 = static_cast<double>(lhs.box[1]);
    const double x2 = static_cast<double>(rhs.box[0]);
    const double y2 = static_cast<double>(rhs.box[1]);

    const double denom = (a1 + a2) * (b1 + b2) - std::pow(c1 + c2, 2.0) + eps;
    const double t1 = (((a1 + a2) * std::pow(y1 - y2, 2.0)) + ((b1 + b2) * std::pow(x1 - x2, 2.0))) / denom * 0.25;
    const double t2 = ((c1 + c2) * (x2 - x1) * (y1 - y2)) / denom * 0.5;
    const double det1 = std::max(0.0, a1 * b1 - std::pow(c1, 2.0));
    const double det2 = std::max(0.0, a2 * b2 - std::pow(c2, 2.0));
    const double t3 = std::log(((a1 + a2) * (b1 + b2) - std::pow(c1 + c2, 2.0)) /
                               (4.0 * std::sqrt(det1 * det2) + eps) + eps) *
                      0.5;

    const double bd = std::clamp(t1 + t2 + t3, eps, 100.0);
    const double hd = std::sqrt(1.0 - std::exp(-bd) + eps);
    return static_cast<float>(1.0 - hd);
}

void append_candidate(ProjectedImage& image,
                      const std::array<float, 4>& box,
                      float score,
                      int cls,
                      const float* extras,
                      std::size_t extras_count,
                      bool obb_mode) {
    const std::size_t row_index = image.candidates.size();
    image.rows.reserve(image.rows.size() + image.cols);
    image.rows.push_back(box[0]);
    image.rows.push_back(box[1]);
    image.rows.push_back(box[2]);
    image.rows.push_back(box[3]);
    image.rows.push_back(score);
    image.rows.push_back(static_cast<float>(cls));
    for (std::size_t i = 0; i < extras_count; ++i) {
        image.rows.push_back(extras[i]);
    }

    Candidate candidate;
    candidate.row_index = row_index;
    candidate.order = row_index;
    candidate.cls = cls;
    candidate.score = score;
    candidate.box = box;
    candidate.angle = obb_mode && extras_count > 0 ? extras[extras_count - 1] : 0.0f;
    candidate.area = obb_mode ? 0.0f : axis_aligned_area(box);
    image.candidates.push_back(candidate);
}

std::vector<std::size_t> sorted_candidate_ids(const ProjectedImage& image, std::size_t max_nms) {
    std::vector<std::size_t> ids(image.candidates.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::sort(ids.begin(), ids.end(), [&](std::size_t lhs, std::size_t rhs) {
        const Candidate& a = image.candidates[lhs];
        const Candidate& b = image.candidates[rhs];
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.order < b.order;
    });
    if (ids.size() > max_nms) {
        ids.resize(max_nms);
    }
    return ids;
}

std::vector<std::size_t> greedy_axis_nms_scalar(const std::vector<std::size_t>& ids,
                                                const std::vector<Candidate>& candidates,
                                                float iou_thres) {
    std::vector<std::size_t> keep;
    std::vector<unsigned char> suppressed(ids.size(), 0);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        keep.push_back(ids[i]);
        for (std::size_t j = i + 1; j < ids.size(); ++j) {
            if (suppressed[j]) {
                continue;
            }
            if (axis_aligned_iou(candidates[ids[i]], candidates[ids[j]]) > iou_thres) {
                suppressed[j] = 1;
            }
        }
    }
    return keep;
}

std::vector<std::size_t> greedy_axis_nms_eigen(const std::vector<std::size_t>& ids,
                                               const std::vector<Candidate>& candidates,
                                               float iou_thres) {
    std::vector<std::size_t> keep;
    if (ids.empty()) {
        return keep;
    }

    std::vector<std::size_t> remaining = ids;
    keep.reserve(ids.size());
    while (!remaining.empty()) {
        const std::size_t current_id = remaining.front();
        keep.push_back(current_id);
        if (remaining.size() == 1) {
            break;
        }

        const Candidate& current = candidates[current_id];
        const std::size_t tail_count = remaining.size() - 1;
        Eigen::ArrayXf x1(tail_count);
        Eigen::ArrayXf y1(tail_count);
        Eigen::ArrayXf x2(tail_count);
        Eigen::ArrayXf y2(tail_count);
        Eigen::ArrayXf areas(tail_count);
        for (std::size_t i = 0; i < tail_count; ++i) {
            const Candidate& candidate = candidates[remaining[i + 1]];
            x1(static_cast<Eigen::Index>(i)) = candidate.box[0];
            y1(static_cast<Eigen::Index>(i)) = candidate.box[1];
            x2(static_cast<Eigen::Index>(i)) = candidate.box[2];
            y2(static_cast<Eigen::Index>(i)) = candidate.box[3];
            areas(static_cast<Eigen::Index>(i)) = candidate.area;
        }

        const Eigen::ArrayXf inter_x1 = x1.cwiseMax(current.box[0]);
        const Eigen::ArrayXf inter_y1 = y1.cwiseMax(current.box[1]);
        const Eigen::ArrayXf inter_x2 = x2.cwiseMin(current.box[2]);
        const Eigen::ArrayXf inter_y2 = y2.cwiseMin(current.box[3]);
        const Eigen::ArrayXf inter_w = (inter_x2 - inter_x1).cwiseMax(0.0f);
        const Eigen::ArrayXf inter_h = (inter_y2 - inter_y1).cwiseMax(0.0f);
        const Eigen::ArrayXf inter = inter_w * inter_h;
        const Eigen::ArrayXf denom = (areas + current.area - inter).cwiseMax(1e-12f);
        const Eigen::ArrayXf iou = inter / denom;

        std::vector<std::size_t> next;
        next.reserve(tail_count);
        for (std::size_t i = 0; i < tail_count; ++i) {
            if (iou(static_cast<Eigen::Index>(i)) <= iou_thres) {
                next.push_back(remaining[i + 1]);
            }
        }
        remaining.swap(next);
    }

    return keep;
}

std::vector<std::size_t> python_style_rotated_nms_scalar(const std::vector<std::size_t>& ids,
                                                         const std::vector<Candidate>& candidates,
                                                         float iou_thres) {
    std::vector<std::size_t> keep;
    keep.reserve(ids.size());
    for (std::size_t pos = 0; pos < ids.size(); ++pos) {
        bool rejected = false;
        for (std::size_t prev = 0; prev < pos; ++prev) {
            if (rotated_prob_iou(candidates[ids[prev]], candidates[ids[pos]]) >= iou_thres) {
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            keep.push_back(ids[pos]);
        }
    }
    return keep;
}

std::vector<std::size_t> python_style_rotated_nms_eigen(const std::vector<std::size_t>& ids,
                                                        const std::vector<Candidate>& candidates,
                                                        float iou_thres) {
    std::vector<std::size_t> keep;
    if (ids.empty()) {
        return keep;
    }

    const Eigen::Index count = static_cast<Eigen::Index>(ids.size());
    Eigen::ArrayXd xs(count);
    Eigen::ArrayXd ys(count);
    Eigen::ArrayXd cov_a(count);
    Eigen::ArrayXd cov_b(count);
    Eigen::ArrayXd cov_c(count);
    Eigen::ArrayXd det(count);

    for (Eigen::Index i = 0; i < count; ++i) {
        const Candidate& candidate = candidates[ids[static_cast<std::size_t>(i)]];
        xs(i) = static_cast<double>(candidate.box[0]);
        ys(i) = static_cast<double>(candidate.box[1]);
        double a = 0.0;
        double b = 0.0;
        double c = 0.0;
        covariance_terms(candidate, a, b, c);
        cov_a(i) = a;
        cov_b(i) = b;
        cov_c(i) = c;
        det(i) = std::max(0.0, a * b - c * c);
    }

    constexpr double eps = 1e-7;
    keep.reserve(ids.size());
    keep.push_back(ids[0]);
    for (Eigen::Index pos = 1; pos < count; ++pos) {
        const auto prev_x = xs.head(pos);
        const auto prev_y = ys.head(pos);
        const auto prev_a = cov_a.head(pos);
        const auto prev_b = cov_b.head(pos);
        const auto prev_c = cov_c.head(pos);
        const auto prev_det = det.head(pos);

        const double x = xs(pos);
        const double y = ys(pos);
        const double a = cov_a(pos);
        const double b = cov_b(pos);
        const double c = cov_c(pos);
        const double det_cur = det(pos);

        const Eigen::ArrayXd denom = ((prev_a + a) * (prev_b + b) - (prev_c + c).square()) + eps;
        const Eigen::ArrayXd t1 = (((prev_a + a) * (y - prev_y).square()) + ((prev_b + b) * (x - prev_x).square())) / denom * 0.25;
        const Eigen::ArrayXd t2 = ((prev_c + c) * (prev_x - x) * (y - prev_y)) / denom * 0.5;
        const Eigen::ArrayXd t3 = ((((prev_a + a) * (prev_b + b) - (prev_c + c).square()) /
                                   (4.0 * (prev_det * det_cur).sqrt() + eps)) + eps).log() * 0.5;
        const Eigen::ArrayXd bd = (t1 + t2 + t3).cwiseMax(eps).cwiseMin(100.0);
        const Eigen::ArrayXd hd = (1.0 - (-bd).exp() + eps).sqrt();
        const Eigen::ArrayXd prob = 1.0 - hd;
        if (!(prob >= static_cast<double>(iou_thres)).any()) {
            keep.push_back(ids[static_cast<std::size_t>(pos)]);
        }
    }

    return keep;
}

std::vector<std::size_t> dispatch_axis_nms(const std::vector<std::size_t>& ids,
                                           const std::vector<Candidate>& candidates,
                                           float iou_thres,
                                           BackendMode backend) {
    return backend == BackendMode::kEigen
               ? greedy_axis_nms_eigen(ids, candidates, iou_thres)
               : greedy_axis_nms_scalar(ids, candidates, iou_thres);
}

std::vector<std::size_t> dispatch_rotated_nms(const std::vector<std::size_t>& ids,
                                              const std::vector<Candidate>& candidates,
                                              float iou_thres,
                                              BackendMode backend) {
    return backend == BackendMode::kEigen
               ? python_style_rotated_nms_eigen(ids, candidates, iou_thres)
               : python_style_rotated_nms_scalar(ids, candidates, iou_thres);
}

std::vector<std::size_t> run_nms(const ProjectedImage& image, const NmsOptions& options) {
    auto active_ids = sorted_candidate_ids(image, options.max_nms);
    if (options.agnostic) {
        const float thres = class_iou_threshold(options, 0);
        auto keep = options.task == TaskMode::kObb
                        ? dispatch_rotated_nms(active_ids, image.candidates, thres, options.backend)
                        : dispatch_axis_nms(active_ids, image.candidates, thres, options.backend);
        if (keep.size() > options.max_det) {
            keep.resize(options.max_det);
        }
        return keep;
    }

    std::unordered_map<int, std::vector<std::size_t>> groups;
    groups.reserve(active_ids.size());
    for (std::size_t id : active_ids) {
        groups[image.candidates[id].cls].push_back(id);
    }

    std::vector<std::size_t> keep;
    keep.reserve(active_ids.size());
    for (auto& entry : groups) {
        const float thres = class_iou_threshold(options, entry.first);
        std::vector<std::size_t> group_keep =
            options.task == TaskMode::kObb
                ? dispatch_rotated_nms(entry.second, image.candidates, thres, options.backend)
                : dispatch_axis_nms(entry.second, image.candidates, thres, options.backend);
        keep.insert(keep.end(), group_keep.begin(), group_keep.end());
    }

    std::sort(keep.begin(), keep.end(), [&](std::size_t lhs, std::size_t rhs) {
        const Candidate& a = image.candidates[lhs];
        const Candidate& b = image.candidates[rhs];
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.order < b.order;
    });
    if (keep.size() > options.max_det) {
        keep.resize(options.max_det);
    }
    return keep;
}

MatrixF materialize_rows(const ProjectedImage& image, const std::vector<std::size_t>& row_ids) {
    MatrixF out;
    out.rows = row_ids.size();
    out.cols = image.cols;
    out.values.resize(out.rows * out.cols);
    for (std::size_t row = 0; row < row_ids.size(); ++row) {
        const std::size_t src_offset = row_ids[row] * image.cols;
        const std::size_t dst_offset = row * out.cols;
        std::copy_n(image.rows.begin() + static_cast<std::ptrdiff_t>(src_offset),
                    static_cast<std::ptrdiff_t>(out.cols),
                    out.values.begin() + static_cast<std::ptrdiff_t>(dst_offset));
    }
    return out;
}

int resolve_nc_v5(std::size_t num_features, const NmsOptions& options) {
    if (options.task == TaskMode::kDet || options.task == TaskMode::kTrack) {
        return static_cast<int>(num_features) - 5;
    }
    if (options.nc <= 0) {
        throw std::invalid_argument("nc must be provided for v5 seg mode.");
    }
    return options.nc;
}

int resolve_nc_v8(std::size_t num_features, const NmsOptions& options) {
    if (options.task == TaskMode::kDet || options.task == TaskMode::kTrack) {
        return static_cast<int>(num_features) - 4;
    }
    if (options.task == TaskMode::kObb && options.nc > 0) {
        return options.nc;
    }
    if (options.task == TaskMode::kSeg && options.nc <= 0) {
        throw std::invalid_argument("nc must be provided for v8 seg mode.");
    }
    return options.nc > 0 ? options.nc : static_cast<int>(num_features) - 5;
}

ProjectedImage project_v5_image(const V5TensorView& tensor,
                                std::size_t batch_index,
                                const NmsOptions& options,
                                int nc,
                                int nm) {
    const bool obb_mode = false;
    const std::size_t extras_count = static_cast<std::size_t>(nm);
    const std::size_t cls_offset = 5;
    const std::size_t extra_offset = 5 + static_cast<std::size_t>(nc);
    ProjectedImage image;
    image.cols = 6 + extras_count;
    const float min_conf = minimum_conf_threshold(options.thresholds);

    for (std::size_t box_idx = 0; box_idx < tensor.num_boxes; ++box_idx) {
        const float* row = tensor.row(batch_index, box_idx);
        const float objectness = row[4];
        if (objectness <= min_conf) {
            continue;
        }

        const auto box = xywh_to_xyxy(row[0], row[1], row[2], row[3]);
        std::vector<float> extras(extras_count, 0.0f);
        for (std::size_t i = 0; i < extras_count; ++i) {
            extras[i] = row[extra_offset + i] * objectness;
        }

        if (options.multi_label && nc > 1) {
            for (int cls = 0; cls < nc; ++cls) {
                const float score = objectness * row[cls_offset + static_cast<std::size_t>(cls)];
                if (score <= class_conf_threshold(options.thresholds, cls) || !class_allowed(options.classes, cls)) {
                    continue;
                }
                append_candidate(image, box, score, cls, extras.data(), extras_count, obb_mode);
            }
            continue;
        }

        int best_cls = -1;
        float best_score = -std::numeric_limits<float>::infinity();
        for (int cls = 0; cls < nc; ++cls) {
            const float score = objectness * row[cls_offset + static_cast<std::size_t>(cls)];
            if (score > best_score) {
                best_score = score;
                best_cls = cls;
            }
        }
        if (best_cls < 0 || !class_allowed(options.classes, best_cls)) {
            continue;
        }
        if (best_score <= class_conf_threshold(options.thresholds, best_cls)) {
            continue;
        }
        append_candidate(image, box, best_score, best_cls, extras.data(), extras_count, obb_mode);
    }

    return image;
}

ProjectedImage project_v8_image(const V8TensorView& tensor,
                                std::size_t batch_index,
                                const NmsOptions& options,
                                int nc,
                                int nm) {
    const bool obb_mode = options.task == TaskMode::kObb;
    const std::size_t extras_count = static_cast<std::size_t>(nm);
    const std::size_t cls_offset = 4;
    const std::size_t extra_offset = 4 + static_cast<std::size_t>(nc);
    ProjectedImage image;
    image.cols = 6 + extras_count;

    for (std::size_t box_idx = 0; box_idx < tensor.num_boxes; ++box_idx) {
        std::array<float, 4> box{};
        if (obb_mode) {
            box = {
                tensor.at(batch_index, 0, box_idx),
                tensor.at(batch_index, 1, box_idx),
                tensor.at(batch_index, 2, box_idx),
                tensor.at(batch_index, 3, box_idx),
            };
        } else {
            box = xywh_to_xyxy(
                tensor.at(batch_index, 0, box_idx),
                tensor.at(batch_index, 1, box_idx),
                tensor.at(batch_index, 2, box_idx),
                tensor.at(batch_index, 3, box_idx)
            );
        }

        std::vector<float> extras(extras_count, 0.0f);
        for (std::size_t i = 0; i < extras_count; ++i) {
            extras[i] = tensor.at(batch_index, extra_offset + i, box_idx);
        }

        if (options.multi_label && nc > 1) {
            for (int cls = 0; cls < nc; ++cls) {
                const float score = tensor.at(batch_index, cls_offset + static_cast<std::size_t>(cls), box_idx);
                if (score <= class_conf_threshold(options.thresholds, cls) || !class_allowed(options.classes, cls)) {
                    continue;
                }
                append_candidate(image, box, score, cls, extras.data(), extras_count, obb_mode);
            }
            continue;
        }

        int best_cls = -1;
        float best_score = -std::numeric_limits<float>::infinity();
        for (int cls = 0; cls < nc; ++cls) {
            const float score = tensor.at(batch_index, cls_offset + static_cast<std::size_t>(cls), box_idx);
            if (score > best_score) {
                best_score = score;
                best_cls = cls;
            }
        }
        if (best_cls < 0 || !class_allowed(options.classes, best_cls)) {
            continue;
        }
        if (best_score <= class_conf_threshold(options.thresholds, best_cls)) {
            continue;
        }
        append_candidate(image, box, best_score, best_cls, extras.data(), extras_count, obb_mode);
    }

    return image;
}

std::vector<std::size_t> topk_by_score(const ProjectedImage& image, std::size_t max_det) {
    std::vector<std::size_t> ids(image.candidates.size());
    std::iota(ids.begin(), ids.end(), 0);
    if (ids.size() <= max_det) {
        return ids;
    }
    ids = sorted_candidate_ids(image, image.candidates.size());
    ids.resize(max_det);
    return ids;
}

MatrixF empty_output(std::size_t cols) {
    MatrixF out;
    out.rows = 0;
    out.cols = cols;
    return out;
}

}  // namespace

TaskMode parse_task_mode(const std::string& task) {
    if (task == "det") {
        return TaskMode::kDet;
    }
    if (task == "seg") {
        return TaskMode::kSeg;
    }
    if (task == "obb") {
        return TaskMode::kObb;
    }
    if (task == "track") {
        return TaskMode::kTrack;
    }
    if (task == "pose") {
        return TaskMode::kPose;
    }
    throw std::invalid_argument("Unsupported task: " + task);
}

BackendMode parse_backend_mode(const std::string& backend) {
    if (backend == "scalar") {
        return BackendMode::kScalar;
    }
    if (backend == "eigen") {
        return BackendMode::kEigen;
    }
    throw std::invalid_argument("Unsupported backend: " + backend);
}

std::vector<MatrixF> non_max_suppression_v5(const float* prediction,
                                            std::size_t batch_size,
                                            std::size_t num_boxes,
                                            std::size_t num_features,
                                            const NmsOptions& options) {
    clamp01(options.thresholds.conf_thres, "conf_thres");
    clamp01(options.thresholds.iou_thres, "iou_thres");
    clamp01(options.thresholds.agnostic_iou_thres, "agnostic_iou_thres");
    const int nc = resolve_nc_v5(num_features, options);
    const int nm = static_cast<int>(num_features) - nc - 5;
    if (nm < 0) {
        throw std::invalid_argument("Invalid v5 feature shape.");
    }

    V5TensorView tensor{prediction, batch_size, num_boxes, num_features};
    std::vector<MatrixF> outputs;
    outputs.reserve(batch_size);

    for (std::size_t batch = 0; batch < batch_size; ++batch) {
        ProjectedImage image = project_v5_image(tensor, batch, options, nc, nm);
        if (image.candidates.empty()) {
            outputs.push_back(empty_output(image.cols));
            continue;
        }
        outputs.push_back(materialize_rows(image, run_nms(image, options)));
    }

    return outputs;
}

std::vector<MatrixF> non_max_suppression_v8(const float* prediction,
                                            std::size_t batch_size,
                                            std::size_t num_features,
                                            std::size_t num_boxes,
                                            const NmsOptions& options) {
    clamp01(options.thresholds.conf_thres, "conf_thres");
    clamp01(options.thresholds.iou_thres, "iou_thres");
    clamp01(options.thresholds.agnostic_iou_thres, "agnostic_iou_thres");
    const int nc = resolve_nc_v8(num_features, options);
    const int nm = static_cast<int>(num_features) - nc - 4;
    if (nm < 0) {
        throw std::invalid_argument("Invalid v8 feature shape.");
    }

    V8TensorView tensor{prediction, batch_size, num_features, num_boxes};
    std::vector<MatrixF> outputs;
    outputs.reserve(batch_size);

    for (std::size_t batch = 0; batch < batch_size; ++batch) {
        ProjectedImage image = project_v8_image(tensor, batch, options, nc, nm);
        if (image.candidates.empty()) {
            outputs.push_back(empty_output(image.cols));
            continue;
        }
        outputs.push_back(materialize_rows(image, run_nms(image, options)));
    }

    return outputs;
}

std::vector<MatrixF> non_max_suppression_end2end(const float* prediction,
                                                 std::size_t batch_size,
                                                 std::size_t num_boxes,
                                                 std::size_t num_features,
                                                 const NmsOptions& options) {
    clamp01(options.thresholds.conf_thres, "conf_thres");
    End2EndTensorView tensor{prediction, batch_size, num_boxes, num_features};
    std::vector<MatrixF> outputs;
    outputs.reserve(batch_size);

    const std::size_t out_cols = num_features;
    for (std::size_t batch = 0; batch < batch_size; ++batch) {
        ProjectedImage image;
        image.cols = out_cols;
        for (std::size_t box_idx = 0; box_idx < num_boxes; ++box_idx) {
            const float* row = tensor.row(batch, box_idx);
            const float score = row[4];
            const int cls = static_cast<int>(row[5]);
            if (!class_allowed(options.classes, cls)) {
                continue;
            }
            if (score < class_conf_threshold(options.thresholds, cls)) {
                continue;
            }

            image.rows.reserve(image.rows.size() + out_cols);
            for (std::size_t col = 0; col < out_cols; ++col) {
                image.rows.push_back(row[col]);
            }

            Candidate candidate;
            candidate.row_index = image.candidates.size();
            candidate.order = candidate.row_index;
            candidate.cls = cls;
            candidate.score = score;
            image.candidates.push_back(candidate);
        }

        if (image.candidates.empty()) {
            outputs.push_back(empty_output(out_cols));
            continue;
        }

        outputs.push_back(materialize_rows(image, topk_by_score(image, options.max_det)));
    }

    return outputs;
}

}  // namespace fast_nms
