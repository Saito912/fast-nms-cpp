# fast_nms_cpp

这是一个基于 C++ 和 `pybind11` 实现的高性能 YOLO NMS 项目，目标是提供可以直接编译成 Python 扩展并打包为 `.whl` 的 NMS 能力。

当前提供以下接口：

- `non_max_suppression_v5`
- `non_max_suppression_v8`
- `non_max_suppression_end2end`

当前支持的任务类型：

- `det`
- `seg`
- `obb`

项目设计目标：

- 与 `box.py` 中的 Python 基线结果保持一致
- 兼顾性能、资源消耗和工程可维护性
- 支持按类别传入独立 `conf/iou` 阈值
- 支持 `agnostic` 模式
- 支持后续在不同架构设备上编译为 Python 的 `whl` 包使用

## 目录

- [1. 项目概览](#1-项目概览)
- [2. 目录结构](#2-目录结构)
- [3. 默认运行策略](#3-默认运行策略)
- [4. 快速开始](#4-快速开始)
- [5. Python 调用方法](#5-python-调用方法)
- [6. 输入输出格式说明](#6-输入输出格式说明)
- [7. 参数说明](#7-参数说明)
- [8. 常用调用示例](#8-常用调用示例)
- [9. wheel 构建说明](#9-wheel-构建说明)
- [10. 编译后测试与验收](#10-编译后测试与验收)
- [11. 测试记录](#11-测试记录)
- [12. 常见问题](#12-常见问题)

## 1. 项目概览

这个项目面向 YOLO 后处理场景，核心能力是把 Python 版本的 NMS 逻辑迁移到 C++，并通过 `pybind11` 暴露给 Python 使用。

当前实现重点如下：

- `v5`、`v8`、`end2end` 三类接口
- 支持 `det`、`seg`、`obb`
- 支持 `agnostic` 模式
- 支持每类独立 `conf` 和 `iou` 阈值
- 支持释放 GIL，便于 Python 多线程场景使用

## 2. 目录结构

```text
bindings/                        pybind11 绑定代码
include/fast_nms/                C++ 公开头文件
src/                             C++ 核心实现
third_party/eigen-3.4.0/         Eigen 依赖
tests/                           测试脚本和 benchmark 脚本
box.py                           Python 基线实现，用于结果对齐
setup.py                         setuptools 打包入口
CMakeLists.txt                   可选的 CMake 构建入口
README.md                        项目说明文档
```

## 3. 默认运行策略

当前绑定层已经实现了按任务自动选择推荐后端的策略：

- `det`: `scalar + release_gil=True`
- `seg`: `scalar + release_gil=True`
- `obb`: `eigen + release_gil=True`

也就是说：

- 如果 Python 侧不主动传 `backend`
- 或者传入 `backend="auto"`

模块会自动按上面的策略选择后端。

这样做的原因是：

- `det`：`scalar` 在当前测试里更稳定，综合性价比更高
- `seg`：`scalar` 和 `eigen` 接近，但默认选择 `scalar` 更稳妥
- `obb`：`eigen` 明显更快，收益比较明确

## 4. 快速开始

### 4.1 安装构建依赖

```powershell
python -m pip install -U pip setuptools wheel build numpy pybind11
```

### 4.2 本地编译扩展

```powershell
python setup.py build_ext --inplace
```

### 4.3 Python 中导入

```python
import numpy as np
import fast_nms_cpp
```

## 5. Python 调用方法

### 5.1 `non_max_suppression_v5`

```python
fast_nms_cpp.non_max_suppression_v5(
    prediction,
    task="det",
    backend="auto",
    release_gil=True,
    conf_thres=0.25,
    iou_thres=0.45,
    agnostic_iou_thres=None,
    class_conf_thres=[],
    class_iou_thres=[],
    classes=[],
    agnostic=False,
    multi_label=False,
    max_det=300,
    nc=0,
    max_nms=30000,
    max_wh=7680.0,
)
```

### 5.2 `non_max_suppression_v8`

```python
fast_nms_cpp.non_max_suppression_v8(
    prediction,
    task="det",
    backend="auto",
    release_gil=True,
    conf_thres=0.25,
    iou_thres=0.45,
    agnostic_iou_thres=None,
    class_conf_thres=[],
    class_iou_thres=[],
    classes=[],
    agnostic=False,
    multi_label=False,
    max_det=300,
    nc=0,
    max_nms=30000,
    max_wh=7680.0,
)
```

### 5.3 `non_max_suppression_end2end`

```python
fast_nms_cpp.non_max_suppression_end2end(
    prediction,
    task="det",
    release_gil=True,
    conf_thres=0.25,
    class_conf_thres=[],
    classes=[],
    max_det=300,
    nm=0,
    nkpt=0,
    ndim=3,
)
```

## 6. 输入输出格式说明

这一部分非常重要，接入前建议先确认模型输出格式和接口期望格式是否一致。

### 6.1 `non_max_suppression_v5` 输入格式

`prediction` 形状必须是：

```text
[batch, boxes, features]
```

常见含义：

- `det`：`features = 5 + nc`
- `seg`：`features = 5 + nc + nm`

其中：

- 前 4 维为 `xywh`
- 第 5 维为 `objectness`
- 后面是类别分数和可选 mask 系数

### 6.2 `non_max_suppression_v8` 输入格式

`prediction` 形状必须是：

```text
[batch, features, boxes]
```

常见含义：

- `det`：`features = 4 + nc`
- `seg`：`features = 4 + nc + nm`
- `obb`：`features = 4 + nc + 1`

其中：

- 前 4 维为框信息
- `det/seg` 下前 4 维是 `xywh`
- `obb` 下前 4 维是 `xywh`，最后 1 维是 `angle`

### 6.3 `non_max_suppression_end2end` 输入格式

支持两种形状：

```text
[boxes, features]
[batch, boxes, features]
```

常见含义：

- `det`：`[x1, y1, x2, y2, score, class_id]`
- `obb`：`[x, y, w, h, score, class_id, angle]`
- `seg`：`[x1, y1, x2, y2, score, class_id, mask_coeffs...]`

注意：

- `end2end` 接口本身不再执行 IoU NMS
- 它只做阈值过滤、类别过滤和 `max_det` 截断

### 6.4 输出格式

三个接口的返回值都是：

```python
List[np.ndarray]
```

长度等于 `batch` 大小，每个元素对应一张图的结果。

#### `det` 输出

```text
[x1, y1, x2, y2, confidence, class]
```

#### `seg` 输出

```text
[x1, y1, x2, y2, confidence, class, mask_coeffs...]
```

#### `obb` 输出

对 `v8 obb`：

```text
[x, y, w, h, confidence, class, angle]
```

## 7. 参数说明

下面按接口把参数解释清楚。

### 7.1 `non_max_suppression_v5` / `non_max_suppression_v8` 通用参数

#### `prediction`

类型：

- `np.ndarray`

含义：

- 模型原始输出张量

要求：

- `v5`：形状必须为 `[batch, boxes, features]`
- `v8`：形状必须为 `[batch, features, boxes]`

#### `task`

类型：

- `str`

可选值：

- `det`
- `seg`
- `obb`

说明：

- `v5` 推荐用于 `det`、`seg`
- `v8` 支持 `det`、`seg`、`obb`
- `end2end` 还可扩展到 `pose`

#### `backend`

类型：

- `str`

可选值：

- `auto`
- `scalar`
- `eigen`

说明：

- `auto`：按任务自动选后端
- `scalar`：标量实现，适合 `det/seg`
- `eigen`：使用 Eigen 加速的路径，适合 `obb`

推荐：

- `det`：`scalar`
- `seg`：`scalar`
- `obb`：`eigen`

#### `release_gil`

类型：

- `bool`

含义：

- 是否在 C++ 核心计算阶段释放 Python GIL

推荐：

- 一般保持 `True`

说明：

- 单线程下通常没有坏处
- 多线程下可以提升吞吐

#### `conf_thres`

类型：

- `float`

含义：

- 全局置信度阈值

作用：

- 用于初筛候选框

取值建议：

- 常见为 `0.25`

#### `iou_thres`

类型：

- `float`

含义：

- 全局 IoU 阈值

作用：

- 用于类别感知 NMS

说明：

- 当 `agnostic=False` 时，通常使用这个阈值

#### `agnostic_iou_thres`

类型：

- `float | None`

含义：

- `agnostic=True` 时用于跨类别 NMS 的 IoU 阈值

说明：

- 如果不传，默认回退到 `iou_thres`
- 如果你想在 `agnostic=True` 时单独控制 IoU，建议显式传入

#### `class_conf_thres`

类型：

- `List[float]`

含义：

- 每个类别单独的置信度阈值

说明：

- 长度应与类别数一致，或者至少覆盖你关心的类别索引
- 若某类未单独设置，则回退到全局 `conf_thres`

使用场景：

- 某些类别容易误检，需要提高置信度阈值
- 某些类别容易漏检，需要降低置信度阈值

#### `class_iou_thres`

类型：

- `List[float]`

含义：

- 每个类别单独的 IoU 阈值

说明：

- 仅在 `agnostic=False` 时有意义
- 若某类未单独设置，则回退到全局 `iou_thres`

#### `classes`

类型：

- `List[int]`

含义：

- 类别过滤白名单

说明：

- 仅保留这些类别
- 传空列表表示不过滤

示例：

```python
classes=[0, 2, 5]
```

表示只保留类别 `0`、`2`、`5`

#### `agnostic`

类型：

- `bool`

含义：

- 是否开启类别无关 NMS

说明：

- `False`：按类别做 NMS
- `True`：忽略类别，所有框一起做 NMS

推荐搭配：

- `agnostic=True` 时，最好传 `agnostic_iou_thres`

#### `multi_label`

类型：

- `bool`

含义：

- 一个框是否允许保留多个类别标签

说明：

- `False`：每个候选框只保留最高分类别
- `True`：一个候选框可能展开成多个类别结果

#### `max_det`

类型：

- `int`

含义：

- 单张图最终最多保留多少个结果

#### `nc`

类型：

- `int`

含义：

- 类别数

说明：

- `det` 下通常可以自动推断
- `seg`、`obb` 下建议显式传入
- 尤其是 `seg`，必须传正确的 `nc`，否则无法正确切分 mask 部分

#### `max_nms`

类型：

- `int`

含义：

- 进入 NMS 前允许参与排序和筛选的最大候选数量

说明：

- 候选太多时会先按分数截断到 `max_nms`
- 用于控制最坏情况下的计算量

#### `max_wh`

类型：

- `float`

含义：

- 类别偏移使用的最大坐标尺度

说明：

- 用于类别感知 NMS 的坐标偏移技巧
- 一般保持默认值即可

### 7.2 `non_max_suppression_end2end` 参数

#### `prediction`

类型：

- `np.ndarray`

形状：

- `[boxes, features]`
- 或 `[batch, boxes, features]`

说明：

- 这是已经完成后处理格式化的结果
- 不再是原始 YOLO head 输出

#### `task`

类型：

- `str`

可选值：

- `det`
- `seg`
- `obb`
- `pose`

#### `release_gil`

类型：

- `bool`

含义：

- 是否在 C++ 计算中释放 GIL

#### `conf_thres`

类型：

- `float`

含义：

- 分数过滤阈值

#### `class_conf_thres`

类型：

- `List[float]`

含义：

- end2end 场景下每类单独的分数阈值

说明：

- 如果你已经在上游做过统一阈值过滤，可以不传

#### `classes`

类型：

- `List[int]`

含义：

- 仅保留指定类别

#### `max_det`

类型：

- `int`

含义：

- 最多保留多少个结果

#### `nm`

类型：

- `int`

含义：

- `seg` 任务下 mask 系数个数

#### `nkpt`

类型：

- `int`

含义：

- `pose` 任务下关键点数量

#### `ndim`

类型：

- `int`

含义：

- 每个关键点的维度，常见为 `2` 或 `3`

## 8. 常用调用示例

### 8.1 `v8 det` 最简单调用

```python
import fast_nms_cpp

outputs = fast_nms_cpp.non_max_suppression_v8(
    prediction,
    task="det",
)
```

说明：

- `backend` 默认 `auto`
- 实际会走 `scalar`
- `release_gil` 默认 `True`

### 8.2 `v8 det` 显式指定推荐模式

```python
outputs = fast_nms_cpp.non_max_suppression_v8(
    prediction,
    task="det",
    backend="scalar",
    release_gil=True,
    conf_thres=0.25,
    iou_thres=0.45,
    max_det=300,
)
```

### 8.3 `v8 det` 每类单独阈值

```python
outputs = fast_nms_cpp.non_max_suppression_v8(
    prediction,
    task="det",
    backend="scalar",
    release_gil=True,
    conf_thres=0.25,
    iou_thres=0.45,
    class_conf_thres=[0.30, 0.45, 0.20],
    class_iou_thres=[0.50, 0.40, 0.55],
    nc=3,
)
```

说明：

- 类别 `0` 的 `conf` 用 `0.30`
- 类别 `1` 的 `conf` 用 `0.45`
- 类别 `2` 的 `conf` 用 `0.20`
- `iou` 同理

### 8.4 `v8 det` 开启 agnostic

```python
outputs = fast_nms_cpp.non_max_suppression_v8(
    prediction,
    task="det",
    agnostic=True,
    agnostic_iou_thres=0.50,
    class_conf_thres=[0.25, 0.35, 0.20],
    nc=3,
)
```

说明：

- 开启 `agnostic=True` 后，所有类别一起做 NMS
- 这时通常只需要单独关心 `agnostic_iou_thres`
- `class_iou_thres` 在这个场景下通常不再作为主要控制参数

### 8.5 `v8 seg` 调用

```python
outputs = fast_nms_cpp.non_max_suppression_v8(
    prediction,
    task="seg",
    backend="scalar",
    release_gil=True,
    conf_thres=0.25,
    iou_thres=0.45,
    nc=80,
)
```

说明：

- `seg` 下请务必传对 `nc`
- 否则类别和 mask 系数的切分会错

### 8.6 `v8 obb` 调用

```python
outputs = fast_nms_cpp.non_max_suppression_v8(
    prediction,
    task="obb",
    backend="eigen",
    release_gil=True,
    conf_thres=0.25,
    iou_thres=0.45,
    nc=15,
)
```

说明：

- `obb` 推荐 `eigen`
- 输入中最后一维需要包含角度 `angle`

### 8.7 `v5 det` 调用

```python
outputs = fast_nms_cpp.non_max_suppression_v5(
    prediction,
    task="det",
    backend="scalar",
    release_gil=True,
    conf_thres=0.25,
    iou_thres=0.45,
)
```

### 8.8 `v5 seg` 调用

```python
outputs = fast_nms_cpp.non_max_suppression_v5(
    prediction,
    task="seg",
    backend="scalar",
    release_gil=True,
    conf_thres=0.25,
    iou_thres=0.45,
    nc=80,
)
```

### 8.9 `end2end det` 调用

```python
outputs = fast_nms_cpp.non_max_suppression_end2end(
    prediction,
    task="det",
    release_gil=True,
    conf_thres=0.25,
    max_det=300,
)
```

### 8.10 `end2end seg` 调用

```python
outputs = fast_nms_cpp.non_max_suppression_end2end(
    prediction,
    task="seg",
    release_gil=True,
    conf_thres=0.25,
    max_det=300,
    nm=32,
)
```

### 8.11 `end2end obb` 调用

```python
outputs = fast_nms_cpp.non_max_suppression_end2end(
    prediction,
    task="obb",
    release_gil=True,
    conf_thres=0.25,
    max_det=300,
)
```

## 9. wheel 构建说明

### 9.1 构建前准备

推荐环境：

- CPython 3.10 或更高版本
- 支持 C++17 的编译器

安装构建依赖：

```powershell
python -m pip install -U pip setuptools wheel build numpy pybind11
```

### 9.2 一个重要原则

这个项目生成的是 Python 原生扩展模块，不是纯 Python 包。

因此 wheel 同时依赖：

- 操作系统
- CPU 架构
- Python 版本

这意味着：

- `win_amd64` 的 wheel 不能直接给 `win_arm64` 用
- `linux_x86_64` 的 wheel 不能直接给 `linux_aarch64` 用
- `cp310` 的 wheel 不能直接给 `cp311` 用

推荐原则：

**在哪个平台部署，就尽量在哪个平台或等价环境上构建 wheel。**

### 9.3 创建干净构建环境

Windows：

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip setuptools wheel build numpy pybind11
```

Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel build numpy pybind11
```

### 9.4 本地调试编译

```powershell
python setup.py build_ext --inplace
```

适合开发调试，不是最终交付的标准方式。

### 9.5 正式构建 wheel

推荐命令：

```powershell
python -m build --wheel
```

也可以：

```powershell
python setup.py bdist_wheel
```

输出目录：

```text
dist/
```

文件名示例：

- `fast_nms_cpp-0.2.0-cp310-cp310-win_amd64.whl`
- `fast_nms_cpp-0.2.0-cp310-cp310-win_arm64.whl`
- `fast_nms_cpp-0.2.0-cp310-cp310-linux_aarch64.whl`

## 10. 编译后测试与验收

wheel 构建完成后，不能只看“构建成功”，必须做安装和测试验证。

### 10.1 新建验证环境

Windows：

```powershell
python -m venv .venv_validate
.venv_validate\Scripts\activate
python -m pip install -U pip
```

Linux：

```bash
python3 -m venv .venv_validate
source .venv_validate/bin/activate
python -m pip install -U pip
```

### 10.2 安装 wheel

Windows：

```powershell
python -m pip install dist\fast_nms_cpp-0.2.0-*.whl numpy pybind11
```

Linux：

```bash
python -m pip install dist/fast_nms_cpp-0.2.0-*.whl numpy pybind11
```

### 10.3 验证导入

```powershell
python -c "import fast_nms_cpp; print('fast_nms_cpp import ok')"
```

### 10.4 必跑测试

#### 测试 A：默认推荐模式的生成数据验证

```powershell
python tests\verify_recommended_default_modes.py
```

它会验证：

- `det` 生成数据结果
- `seg` 生成数据结果
- `obb` 生成数据结果
- 默认自动后端是否等价于显式推荐后端
- 默认模式是否与 Python 基线一致

期望输出：

```text
Generated-data tests passed for recommended default modes: det/seg -> scalar + release_gil=True, obb -> eigen + release_gil=True.
```

#### 测试 B：完整 Python 对齐回归测试

```powershell
python tests\verify_against_python.py
```

它会验证：

- `v5 det`
- `v5 seg`
- `v8 det`
- `v8 seg`
- `v8 obb`
- `end2end`
- `scalar` 与 `eigen`
- `release_gil=False` 与 `release_gil=True`
- 每类独立阈值
- `agnostic` 模式

期望输出：

```text
All scalar/eigen C++ outputs match the Python baseline for both GIL modes and the custom threshold smoke tests.
```

#### 测试 C：真实数据一致性测试

当前真实资源目录：

```text
tests/nms_test_resource/
```

执行命令：

```powershell
python tests\benchmark_python_cpp_gil.py --mode consistency --case yolov5 --impl cpp_release_gil
python tests\benchmark_python_cpp_gil.py --mode consistency --case yolo11 --impl cpp_release_gil
```

期望结果：

- `mismatches=0`
- `max_abs_diff=0.0`

#### 测试 D：后端性能对比

```powershell
python tests\benchmark_scalar_vs_eigen.py
```

它会输出 `det / seg / obb` 的 `scalar` 与 `eigen` 对比结果。

建议解读：

- `det`：通常优先 `scalar`
- `seg`：通常优先 `scalar`
- `obb`：通常优先 `eigen`

#### 测试 E：真实数据下 Python / C++ / GIL 对比

```powershell
python tests\benchmark_python_cpp_gil.py
```

建议重点关注：

- `release_gil=True` 是否保留
- 多线程吞吐是否正常
- 是否出现明显性能回退

### 10.5 发布前验收标准

建议满足以下全部条件再交付：

1. wheel 可以在干净环境中安装成功。
2. `import fast_nms_cpp` 成功。
3. `python tests\verify_recommended_default_modes.py` 通过。
4. `python tests\verify_against_python.py` 通过。
5. 真实数据一致性测试中 `mismatches=0`。
6. 性能结果没有明显异常回退。

### 10.6 建议执行顺序

建议算法工程师按下面顺序执行：

1. 构建 wheel。
2. 创建新的验证环境。
3. 安装 wheel。
4. 执行 import 冒烟测试。
5. 跑 `verify_recommended_default_modes.py`。
6. 跑 `verify_against_python.py`。
7. 跑真实数据一致性测试。
8. 正确性通过后再跑 benchmark。

## 11. 测试记录

下面这组记录为本项目在 `2026-04-01` 基于当前仓库版本实际执行得到的测试结果，可作为后续回归的参考基线。

说明：

- 测试机器和编译器不同，绝对耗时可能变化
- 但正确性结论和推荐后端结论应尽量保持一致
- 如果后续某次提交让这些结论明显反转，建议重点排查

### 11.1 正确性测试结果

执行命令：

```powershell
python tests\verify_recommended_default_modes.py
python tests\verify_against_python.py
```

结果：

- `det / seg / obb` 生成数据默认模式测试通过
- `v5 det`、`v5 seg`、`v8 det`、`v8 seg`、`v8 obb`、`end2end` 全部与 Python 基线一致
- `scalar / eigen`
- `release_gil=False / True`
- 每类独立阈值与 `agnostic` 烟测通过

原始输出：

```text
Generated-data tests passed for recommended default modes: det/seg -> scalar + release_gil=True, obb -> eigen + release_gil=True.
All scalar/eigen C++ outputs match the Python baseline for both GIL modes and the custom threshold smoke tests.
```

### 11.2 生成数据性能记录

执行命令：

```powershell
python tests\benchmark_scalar_vs_eigen.py
```

结果：

| Case | Scalar Mean | Eigen Mean | Scalar Peak WS | Eigen Peak WS | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| `v8_det_8400` | `12.478 ms` | `15.119 ms` | `38.2 MB` | `38.2 MB` | `det` 推荐 `scalar` |
| `v8_seg_8400_nm32` | `212.491 ms` | `194.173 ms` | `39.9 MB` | `39.1 MB` | `seg` 两者接近，默认仍保持 `scalar` |
| `v8_obb_3000` | `9.128 ms` | `2.744 ms` | `35.8 MB` | `36.2 MB` | `obb` 明显推荐 `eigen` |

说明：

- `det` 上 `scalar` 仍然更合适
- `seg` 上本次 `eigen` 略快，但幅度不大，默认策略仍建议 `scalar`
- `obb` 上 `eigen` 优势非常明确

### 11.3 真实数据一致性与 GIL 记录

执行命令：

```powershell
python tests\benchmark_python_cpp_gil.py
```

测试环境说明：

- 线程数：`4`
- `OMP/MKL/OpenBLAS/NUMEXPR` 线程均固定为 `1`
- 真实资源目录：`tests/nms_test_resource/`

#### `yolov5`，`v5 det`，499 帧

一致性结果：

- `cpp_hold_gil`: `mismatches=0`, `max_abs_diff=0`
- `cpp_release_gil`: `mismatches=0`, `max_abs_diff=0`

单线程延迟：

- `pure_python`: `2.024 ms`
- `cpp_hold_gil`: `0.328 ms`
- `cpp_release_gil`: `0.335 ms`

4 线程吞吐：

- `pure_python`: `1t=1017.173 ms`, `4t=1921.974 ms`, `speedup=0.529x`
- `cpp_hold_gil`: `1t=175.433 ms`, `4t=186.027 ms`, `speedup=0.943x`
- `cpp_release_gil`: `1t=173.317 ms`, `4t=62.446 ms`, `speedup=2.775x`

#### `yolo11`，`v8 det`，499 帧

一致性结果：

- `cpp_hold_gil`: `mismatches=0`, `max_abs_diff=0`
- `cpp_release_gil`: `mismatches=0`, `max_abs_diff=0`

单线程延迟：

- `pure_python`: `1.257 ms`
- `cpp_hold_gil`: `0.206 ms`
- `cpp_release_gil`: `0.208 ms`

4 线程吞吐：

- `pure_python`: `1t=640.064 ms`, `4t=968.062 ms`, `speedup=0.661x`
- `cpp_hold_gil`: `1t=110.155 ms`, `4t=111.764 ms`, `speedup=0.986x`
- `cpp_release_gil`: `1t=115.836 ms`, `4t=38.762 ms`, `speedup=2.988x`

结论：

- 真实 `det` 数据上，C++ 结果与 Python 全量一致
- `release_gil=True` 在多线程场景下有明确收益
- 当前默认策略 `det -> scalar + release_gil=True` 是合理的

