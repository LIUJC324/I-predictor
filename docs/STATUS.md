# 当前状态

更新时间：2026-06-24

## 已完成

1. 建立了独立的人车轨迹预测仓库，核心代码位于 `src/`，运行脚本位于 `scripts/`。
2. 统一了检测帧、轨迹观测和 motion sample 的 JSONL 数据结构。
3. 实现了轻量 `SimpleTrackManager`，可从检测框生成 `track_id`、速度、track age、miss streak、bbox area ratio、速度跳变等质量特征。
4. 实现并训练了当前主干 `TransformerFusionPredictor`。
5. 建立了 KITTI 像素域 checkpoint 和 target-domain public-video 微调 checkpoint。
6. 建立了固定诊断集：白天道路、夜间道路、拥挤人车混行 3 段公开视频。
7. 建立了模型 vs 常速度 baseline 的固定评估配置。
8. 建立了三路 A/B 视频渲染：历史轨迹、常速度预测、KITTI checkpoint、target-domain checkpoint。

## 当前可复现结果

主要展示 checkpoint：

- `outputs/train_runs/run_20260624_010107/best.pt`
- 配置：`configs/target_domain_finetune.yaml`
- 数据域：公开视频像素平面伪标签

固定评估结果：

- target-domain ADE: `10.1820`
- target-domain FDE: `14.9319`
- constant-velocity ADE: `39.4198`
- constant-velocity FDE: `64.6539`

这说明当前 target-domain checkpoint 在同域验证上明显优于常速度 baseline。

## 当前可展示内容

- `python scripts/smoke_test_pipeline.py`：基础链路自检。
- `python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto`：指标复现。
- `python scripts/render_diagnostic_ab_videos.py --config configs/diagnostic_set.yaml`：生成三段 A/B 效果视频。
- `outputs/effect_videos/diagnostic_ab/`：当前展示视频输出目录。

## 当前主要问题

1. `SimpleTrackManager` 仍是轻量 IoU tracker，拥挤、遮挡、近景大框下容易出现 ID 抖动。
2. 公开视频伪标签不等于人工真值，只适合展示、回归和相对对比。
3. 像素域轨迹没有相机标定，不应解释为真实世界米制轨迹。
4. 夜间和拥挤场景仍存在短轨迹比例高的问题，当前诊断视频约有一半 track 属于短轨迹。
5. 答辩材料还需要整理失败案例、A/B 截图和下一步改进说明。

## 下一步优先级

1. 不改 `TransformerFusionPredictor` 主干，先继续优化 tracker 和输入过滤。
2. 引入或对比 ByteTrack/SORT 类 stronger tracker。
3. 继续完善 track 诊断统计：ID switch proxy、短轨迹比例、遮挡/拥挤 proxy。
4. 只在 tracker 和数据链路稳定后，再考虑轻量邻居上下文或多假设输出头。
