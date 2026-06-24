# i-predictor

`i-predictor` 是一个面向智能驾驶展示场景的人车轨迹预测项目。项目目标不是替代上游检测器，而是在已有检测结果之上完成目标关联、历史轨迹建模、未来轨迹预测和视频叠画展示，帮助回答“场景中行人或车辆接下来可能往哪里走”。

本项目是大创/答辩导向的原型系统，近期重点是建立可信的评估与展示闭环：固定诊断视频、固定 checkpoint、固定检测与 tracker 参数，先把数据域、坐标尺度、跟踪抖动和可视化误导排查清楚，再决定是否改模型结构。

## Project Background

智能驾驶感知通常先解决“现在有什么、在哪里”的问题，例如 YOLO 检测出的车辆、行人、骑行者框。轨迹预测进一步关注“未来几个时间步目标会移动到哪里”。这对风险预警、交互理解和驾驶决策都有价值。

当前仓库采用像素平面轨迹预测作为主展示域：输入来自视频逐帧检测框，经过轻量 tracker 得到 `track_id`、历史中心点、速度、bbox 尺寸和质量特征，再由 `TransformerFusionPredictor` 输出未来轨迹点。AV2 这类 agent-centric 米制数据只作为离线研究方向，不直接混入公开视频展示结论。

## Current Result

当前推荐展示模型：

- checkpoint: `outputs/train_runs/run_20260624_010107/best.pt`
- config: `configs/target_domain_finetune.yaml`
- domain: public-video pixel pseudo-labels

固定 baseline 对比结果见 `outputs/diagnostics/baseline_comparison.md`：

| Model | Domain | ADE | FDE | CV ADE | CV FDE | FDE gain |
|---|---|---:|---:|---:|---:|---:|
| KITTI-v2 current | KITTI pixel | 4.8673 | 8.4089 | 8.0589 | 15.4156 | 7.0067 |
| target-domain finetune | public-video pixel | 10.1820 | 14.9319 | 39.4198 | 64.6539 | 49.7219 |

结论：当前 target-domain checkpoint 在同域伪标签验证上明显优于常速度 baseline。视频观感仍主要受检测框质量、近景透视、ID 抖动和短轨迹误触发影响，因此下一步优先改 tracker 与展示链路，而不是重写模型主干。

## Architecture

```text
Raw video / YOLO JSON / RGBT result / KITTI labels
        |
        v
FrameDetections JSONL
        |
        v
SimpleTrackManager
        |
        v
MotionPredictionSample JSONL
        |
        v
MotionPredictionDataset
        |
        v
TransformerFusionPredictor
        |
        v
ADE/FDE metrics + diagnostic videos
```

核心模块：

- `src/data/structures.py`: 统一数据结构，包括 detection、frame、track observation 和 motion sample。
- `src/tracking/tracker.py`: 轻量 tracking-by-detection baseline，写入 track age、miss streak、bbox area ratio、速度跳变等质量特征。
- `src/prediction/dataset.py`: 将 JSONL 样本转换为模型输入，支持像素域和 agent-centric 变换。
- `src/prediction/models/transformer_fusion_predictor.py`: 当前主干模型，融合历史状态、空间 patch、质量特征和误差反馈。
- `src/prediction/metrics.py`: ADE、FDE、velocity L1、point RMSE 等指标。

## Main Features

- 多源输入标准化：支持 YOLO、RGBT 检测结果和 KITTI tracking 标签转换。
- 轨迹样本构建：从连续检测帧生成 `history/future` 样本。
- 目标域微调：从 KITTI 像素域 checkpoint 继续训练公开视频伪标签数据。
- 固定诊断集：白天道路、夜间道路、拥挤人车混行 3 段公开视频。
- 三路 A/B 视频：同一画面叠加历史轨迹、常速度 baseline、KITTI checkpoint 和 target-domain checkpoint。
- 输入质量保护：支持最小置信度、最小 track age、最大 bbox 面积比例、异常速度跳变过滤。

## Repository Layout

```text
configs/   Training, evaluation, diagnostic, and finetune YAML files
docs/      Planning, checkpoint matrix, testing notes, and diagnostic docs
scripts/   Data conversion, training, evaluation, and video rendering scripts
src/       Reusable Python package code
outputs/   Local generated artifacts, ignored by git
datasets/  Local datasets and pseudo-label packs, ignored by git
```

## Quick Commands

Run from the repository root.

```powershell
python scripts/smoke_test_pipeline.py
```

Build or refresh the fixed diagnostic set:

```powershell
python scripts/build_diagnostic_set.py --config configs/diagnostic_set.yaml
```

Audit coordinate domain, checkpoint metadata, horizon, and diagnostic artifacts:

```powershell
python scripts/audit_prediction_artifacts.py `
  --config configs/diagnostic_set.yaml `
  --output-json outputs/diagnostics/artifact_audit.json `
  --output-md outputs/diagnostics/artifact_audit.md
```

Run model-vs-constant-velocity comparison:

```powershell
python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto
```

Render the three-way diagnostic videos:

```powershell
python scripts/render_diagnostic_ab_videos.py --config configs/diagnostic_set.yaml
```

Outputs of interest:

- `outputs/diagnostics/baseline_comparison.md`
- `outputs/diagnostics/public_video_v1/diagnostic_manifest.json`
- `outputs/effect_videos/diagnostic_ab/`

## Recommended Reading

1. `AGENTS.md`: contributor guide and repo conventions.
2. `docs/STATUS.md`: current project state and known gaps.
3. `docs/DIAGNOSTIC_EVALUATION.md`: diagnostic set, filters, artifact audit, and A/B rendering workflow.
4. `docs/CHECKPOINT_MATRIX.md`: checkpoint domain boundaries and safe usage.
5. `docs/TESTING.md`: smoke tests, audits, metrics, and video checks.
6. `docs/PLANNING.md`: staged improvement plan.
7. `docs/PUBLIC_VIDEO_PIPELINE.md`: public-video pseudo-label and target-domain finetune workflow.

## Limitations

- Current tracker is still a lightweight IoU tracker; crowded scenes and occlusion still produce ID switches.
- Public-video pseudo labels are not human-verified ground truth, so they are suitable for demo and relative regression, not safety claims.
- Pixel-domain predictions are camera-view dependent; without calibration they should not be interpreted as metric-world planning trajectories.
- Non-pixel or calibrated-world datasets must not be mixed into pixel-video overlays without explicit coordinate mapping.

## Next Engineering Focus

1. Keep `outputs/train_runs/run_20260624_010107/best.pt` as the current display baseline.
2. Improve tracker quality and short-track filtering before changing model architecture.
3. Record every video experiment through `configs/diagnostic_set.yaml`, `diagnostic_manifest.json`, and A/B output paths.
4. Consider lightweight neighbor context only if the target-domain checkpoint still loses to constant velocity after tracker/input cleanup.
