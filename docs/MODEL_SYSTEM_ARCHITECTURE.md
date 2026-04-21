# 模型系统架构

本文档描述当前 `i-predictor` 仓库中已经落地的模型系统架构，重点覆盖数据接入方式、训练链路、推理展示链路，以及预测器内部结构。

## 1. 系统级架构图

```mermaid
flowchart LR
    subgraph 上游输入
        A1[原始视频]
        A2[KITTI 跟踪标注]
        A3[YOLO JSON 或 JSONL]
        A4[RGBT 检测结果]
    end

    subgraph 数据标准化
        B1[convert_kitti_tracking_labels_to_yolo_jsonl.py]
        B2[convert_yolo_results_to_motion_jsonl.py]
        B3[convert_rgbt_results_to_motion_jsonl.py]
        B4[FrameDetections JSONL]
    end

    subgraph 跟踪与样本构建
        C1[SimpleTrackManager]
        C2[build_motion_prediction_dataset.py]
        C3[MotionPredictionSample JSONL]
    end

    subgraph 训练流水线
        D1[configs/*.yaml]
        D2[MotionPredictionDataset]
        D3[DataLoader]
        D4[TransformerFusionPredictor]
        D5[train_motion_predictor.py]
        D6[best.pt 与 last.pt]
        D7[metrics.jsonl metrics.csv training.log]
    end

    subgraph 推理与可视化
        E1[demo_motion_predictor.py]
        E2[generate_model_effect_video.py]
        E3[generate_kitti_preview_video.py]
        E4[轨迹预测结果]
        E5[预览视频或效果视频]
    end

    A2 --> B1
    A3 --> B2
    A4 --> B3
    B1 --> B4
    B2 --> B4
    B3 --> B4
    B4 --> C1
    C1 --> C2
    C2 --> C3

    C3 --> D2
    D1 --> D5
    D2 --> D3
    D3 --> D5
    D5 --> D4
    D4 --> D6
    D5 --> D7

    C3 --> E1
    D6 --> E1
    E1 --> E4

    A1 --> E2
    D6 --> E2
    E2 --> E5

    A2 --> E3
    E3 --> E5
```

## 2. 预测器内部结构

```mermaid
flowchart LR
    H1[history_states 历史状态]
    H2[spatial_tensor 空间张量]
    H3[quality_features 质量特征]
    H4[recent_error 最近误差]

    T1[TemporalHistoryTransformer]
    T2[SpatialEncoder CNN]
    T3[ModalQualityEncoder MLP]
    T4[EvolutionGate]

    F1[融合权重]
    F2[分支权重]
    F3[融合特征]
    F4[short_term_proj]
    F5[maneuver_proj]
    F6[混合特征]
    F7[TrajectoryHead]

    O1[future_points]
    O2[future_velocities]
    O3[uncertainty]

    H1 --> T1
    H2 --> T2
    H3 --> T3
    H4 --> T4
    T1 --> T4
    T2 --> T4
    T3 --> T4

    T4 --> F1
    T4 --> F2
    T1 --> F3
    T2 --> F3
    T3 --> F3
    F1 --> F3

    F3 --> F4
    F3 --> F5
    F2 --> F6
    F4 --> F6
    F5 --> F6
    F6 --> F7
    F7 --> O1
    F7 --> O2
    F7 --> O3
```

## 3. 主要运行产物

| 阶段 | 主要产物 | 含义 |
| --- | --- | --- |
| 标准化 | `FrameDetections` JSONL | 统一的帧级检测记录 |
| 样本构建 | `MotionPredictionSample` JSONL | 带 `history` 与 `future` 窗口的监督样本 |
| 训练 | `best.pt`, `last.pt` | 训练后的预测器 checkpoint |
| 评估 | `metrics.jsonl`, `metrics.csv`, `training.log` | 损失与轨迹评估指标 |
| 可视化 | 预览或效果 `.mp4` | 定性展示输出 |

## 4. 建议阅读顺序

1. 先看 `README.md`，了解项目定位与上下游分工。
2. 再看 `scripts/prepare_motion_samples_from_yolo.py` 和 `scripts/build_motion_prediction_dataset.py`，理解数据链路。
3. 然后看 `src/prediction/dataset.py` 与 `src/prediction/models/transformer_fusion_predictor.py`、`fusion_components.py`，理解模型输入与网络结构。
4. 最后看 `scripts/train_motion_predictor.py` 和 `scripts/generate_model_effect_video.py`，理解训练与部署式展示用法。
