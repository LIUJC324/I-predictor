# 下一阶段计划

更新时间：2026-06-24

当前已经完成 target-domain public-video 微调，并在同域验证上明显优于常速度 baseline：FDE `14.9319` vs `64.6539`。因此近期不继续盲目加训，也不重写 `TransformerFusionPredictor` 主干。

## 当前基线

- 主展示 checkpoint: `outputs/train_runs/run_20260624_010107/best.pt`
- KITTI baseline checkpoint: `outputs/train_runs/run_20260420_234823/best.pt`
- 诊断集配置: `configs/diagnostic_set.yaml`
- 指标对比配置: `configs/baseline_comparison.yaml`
- A/B 输出目录: `outputs/effect_videos/diagnostic_ab/`

## 阶段 1：冻结展示闭环

目标：确保每轮效果视频都可复现。

保留并固定：

- 3 段诊断视频
- YOLO 权重和置信度
- tracker 参数
- bbox/track/速度过滤阈值
- checkpoint 路径
- 输出目录和命令记录

验收：

```powershell
python scripts/build_diagnostic_set.py --config configs/diagnostic_set.yaml
python scripts/audit_prediction_artifacts.py --config configs/diagnostic_set.yaml --output-json outputs/diagnostics/artifact_audit.json --output-md outputs/diagnostics/artifact_audit.md
```

`artifact_audit.md` 应无 warning。

## 阶段 2：优先改 tracker 与输入质量

当前主要问题不是模型指标，而是视频观感中的输入链路问题：

- 近景大框
- ID 抖动
- 短轨迹误触发
- 夜间低光和拥挤遮挡

下一步优先做：

1. 保留 `SimpleTrackManager` 作为 baseline。
2. 引入可选 stronger tracker，例如 SORT/ByteTrack 类方案。
3. 记录 track 数、短轨迹比例、最大 bbox 占比、速度跳变次数。
4. 做单变量 A/B：只改 tracker 或只改过滤阈值。

验收：

```powershell
python scripts/render_diagnostic_ab_videos.py --config configs/diagnostic_set.yaml
```

人工检查夜间和拥挤场景，确认近景大框少画预测线、短轨迹少触发。

## 阶段 3：必要时重建伪标签并微调

只有当 tracker 或过滤策略发生明显变化，才重新生成 motion samples 并考虑微调。

推荐流程：

```powershell
python scripts/build_diagnostic_set.py --config configs/diagnostic_set.yaml
python scripts/train_motion_predictor.py --config configs/target_domain_finetune.yaml --reinit-schedule
python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto
```

验收：

- target-domain FDE 不低于当前基线。
- 至少 2 段诊断视频主观观感改善。
- 失败案例被记录到答辩材料中。

## 阶段 4：最后再考虑模型小改

只有在完成 tracker/filter 修复后，target-domain checkpoint 仍系统性输给常速度 baseline，才考虑模型结构改动。

优先级：

1. 加轻量邻居上下文：最近 K 个邻居的相对位置和速度摘要。
2. 增加多假设输出头或更合理的不确定度监督。
3. 暂不切换大型端到端预测框架，避免把检测/跟踪问题误判成模型主干问题。

## 每轮实验记录格式

每轮实验至少记录：

- 日期
- 变更变量
- 配置文件
- checkpoint
- 数据域
- ADE/FDE/CV 指标
- A/B 视频路径
- 主观问题描述
- 是否进入下一轮
