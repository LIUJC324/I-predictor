# i-predictor 路线图

## 项目边界

本项目不负责重新实现多模态检测器。  
本项目负责把外部检测结果转成：

- 连续轨迹
- 时空融合特征
- 自适应演进预测
- 未来运动结果

## 系统主链路

`Detection Source -> Tracking -> Temporal/Spatial/Quality Encoding -> Evolution Gate -> Future Trajectory`

## 当前可复现模型

### 可直接复用的上游模型

1. `RGB-T FCOS Detector`
   - 来源：`rgbt_uav_detection`
   - 用途：当前阶段的主观测器
2. `RGB-only YOLO-OBB`
   - 来源：`rgbt_uav_detection`
   - 用途：后续更稳定几何状态表达的候选观测器

### 本项目当前可复现的模型骨架

1. `SimpleTrackManager`
   - 类型：轻量 tracking-by-detection
   - 输出：`track_id + velocity + bounded history`
2. `SpatiotemporalFusionPredictor`
   - 类型：时空融合演进预测器 v0 骨架
   - 输入：历史状态、局部空间特征、质量特征、最近误差
   - 输出：未来轨迹、未来速度、不确定度、融合权重

## 当前目标定义

### 任务目标

给定单个目标最近 `N` 帧状态与局部多模态观测，预测未来 `K` 步运动轨迹。

### 第一版输入

1. 历史状态：
   - `center_x`
   - `center_y`
   - `velocity_x`
   - `velocity_y`
   - `width`
   - `height`
   - `angle`
   - `confidence`
2. 空间特征：
   - 当前目标局部 `RGB/T` patch
3. 质量特征：
   - `rgb_brightness`
   - `thermal_contrast`
   - `occlusion_score`
   - 最近预测误差

### 第一版输出

1. 未来 `K` 步轨迹点
2. 未来 `K` 步速度
3. 每一步预测不确定度
4. 各特征分支融合权重

## 推荐阶段

### Stage 1

目标：尽快形成独立项目雏形

交付：

- 独立项目目录
- 轨迹数据结构定义
- 预测任务定义
- 最小 demo 路线
- 第一版 tracker 与 predictor 骨架

### Stage 2

目标：打通可训练 baseline

交付：

- 历史窗口样本构建
- `GRU/LSTM + CNN + MLP + Gate` 模型
- `ADE/FDE` 评估

### Stage 3

目标：强化“演进算法”表达

交付：

- 双预测头
- 质量感知门控
- 误差反馈自适应
- ablation 对比

## 第一版最小算法定义

### 输入

- 历史 `N` 帧目标状态
- 当前局部 `RGB/T` patch
- 模态质量与检测质量特征
- 最近若干步预测误差

### 输出

- 未来 `K` 步轨迹点
- 可选未来速度
- 可选不确定度

### 算法核心

1. 用时序编码器提取运动动态
2. 用空间编码器提取邻域环境
3. 用质量编码器提取观测可靠性
4. 用演进门控动态决定融合权重
5. 用预测头输出未来轨迹

## 和 rgbt_uav_detection 的接口建议

建议先通过文件或 HTTP 对接，避免一开始就做强耦合代码依赖。

输入字段建议至少包括：

- `session_id`
- `frame_index`
- `frame_timestamp`
- `detections`
- `image_size`
- `model_version`

每个 detection 建议补：

- `track_id`
- `center`
- `bbox`
- `confidence`
- `class_name`

## 近期优先事项

1. 定义轨迹缓存格式
2. 搭 `tracking/` 模块
3. 搭 `prediction/` 模块
4. 写 `build_motion_dataset` 脚本
5. 写 `demo_motion_predictor` 脚本

## 当前进度

截至 `2026-04-15`：

1. 已完成
   - 独立目录初始化
   - 项目边界定义
   - 第一版数据结构
   - `SimpleTrackManager`
   - `SpatiotemporalFusionPredictor`
   - `build_motion_prediction_dataset.py`
   - `MotionPredictionDataset`
   - `metrics.py`
   - `train_motion_predictor.py`
   - `demo_motion_predictor.py`
2. 下一步
   - 真实样本构建
   - 第一轮真实训练
   - 对接与可视化
