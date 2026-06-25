# 下一阶段计划

更新时间：2026-06-25

当前项目已经具备标准化数据结构、轻量 tracker、`TransformerFusionPredictor`、KITTI/公开视频像素域 checkpoint、baseline comparison 和诊断视频链路。下一阶段目标不是单纯优化展示效果，而是把项目推进为完整可运行、可复现、可评估、可扩展的智驾场景人车轨迹预测系统。

## 阶段 1：工程可运行性固化

已落地：

- `requirements.txt` 作为环境安装入口。
- `scripts/health_check.py --profile core` 覆盖编译和 smoke。
- `scripts/health_check.py --profile full` 覆盖 artifact audit 和 baseline comparison。
- README 明确主流程：检测结果/视频 → frames JSONL → tracks → motion samples → train/eval → prediction output。

验收：

```powershell
python scripts/health_check.py --profile core
```

新环境无需下载大数据或权重即可验证基础链路。

## 阶段 2：数据与评估体系升级

已落地：

- `scripts/split_motion_samples.py` 已用于目标域公开伪标签包的 session 级划分。
- `configs/target_domain_finetune_session_split.yaml` 固化 train/val/test 文件入口。
- `motion_samples_split_manifest.json` 记录 session 归属、样本数、类别分布和 history/future 长度。
- `configs/public_video_v2.yaml` 固定 10 段 Mixkit 公开视频的来源、license、用途和场景标签，其中 9 段进入 train/val/test，1 段保留为 `qualitative_only`。
- `scripts/build_public_video_pack.py` 可按配置构建下一版公开伪标签包。

下一步优先：

1. 已正式构建 `public_video_v2`，并用 `--pack-config` 固化 usage/session split。
2. 先针对拥挤横穿短轨迹问题调 tracker lifecycle 和过滤阈值。
3. 再用 public-v2 session split 配置做短轮目标域训练，并与历史随机划分结果分开记录。
4. 分场景统计指标：白天、夜间、拥挤、近景大框、短轨迹、低置信度。
5. 每个 checkpoint 记录数据域、坐标系、样本数、配置、指标和命令。

验收：

- 每个结果都能追溯到 `configs/`、checkpoint、数据版本和输出目录。
- 最终结论不依赖随机划分或单段视频。

## 阶段 3：跟踪鲁棒性增强

已落地：

- `tracker_type: simple_iou | sort_like`。
- `sort_like` 使用常速度预测框、中心距离门控和低置信二阶段匹配。
- 诊断统计包含短轨迹比例、bbox 占比、速度跳变和 ID switch proxy。
- `scripts/run_tracker_ab.py` 可在既有诊断 `frames.jsonl` 上自动生成 tracker A/B 报告。
- 当前 A/B 显示 `sort_like` 在白天和夜间有改善，但拥挤路口 ID switch proxy 变差。
- `scripts/tune_tracker_lifecycle.py` 已验证固定 lifecycle 候选，当前没有候选满足 public-v2 选择规则。
- `simple_iou` 已提供默认关闭的中心距离 fallback 实验入口，参数为 `center_fallback_distance`、`center_fallback_min_iou`、`center_fallback_max_speed`、`center_fallback_max_scale_ratio` 和 `center_fallback_min_velocity_cosine`。当前 public-v2 调参显示，未门控版本会显著放大速度跳变；加入速度、尺度和运动方向门控后仍无法同时满足短轨迹改善与 ID 稳定，因此不进入默认配置。

下一步：

1. 保留 `simple_iou` 默认值，不采用当前 lifecycle 候选参数。
2. 针对拥挤横穿场景设计带身份一致性和遮挡状态的轨迹延续策略，避免单纯中心距离放宽导致 ID switch。
3. 将 `sort_like` 与 center fallback 作为伪标签生成候选，但必须先通过拥挤场景复核。
4. 若轻量策略仍不能降低短轨迹且保持速度稳定，再考虑引入外部 ByteTrack/SORT 实现。

验收：

- 同一模型下，夜间和拥挤场景短轨迹比例下降。
- `velocity_jump_count` 和 `id_switch_proxy_count` 不高于 `simple_iou`。

## 阶段 4：预测模型实用性增强

已落地：

- `TrajectoryPrediction` 增加 `coordinate_frame`、`prediction_status`、`history_points` 和 `quality_diagnostics`。
- `src/serving/` 支持低质量输入输出 no-predict 状态，而不是盲目输出轨迹。
- `scripts/calibrate_uncertainty_threshold.py` 可在验证集上统计 uncertainty 与 ADE/FDE 的关系。
- 当前 public-v2 推荐 `max_mean_uncertainty≈43.22`，保留率约 75%，拒绝样本 FDE 明显更高。
- `scripts/eval_scene_slices.py` 可按类别、session、场景标签和质量切片输出 ADE/FDE 与常速度 baseline。

下一步：

1. 在更多诊断视频上验证 `max_mean_uncertainty≈43.22` 的误拒绝和漏拒绝情况。
2. 加轻量邻居上下文：最近 K 个目标的相对位置、速度、类别和距离摘要。
3. 必要时增加多假设输出头，但不切换大型端到端框架。

验收：

- 模型 ADE/FDE 优于常速度 baseline。
- 低质量输入下错误预测减少，`prediction_status` 分布可解释。

## 阶段 5：坐标表达走向实用

已落地：

- `coordinate_frame` 明确区分 `pixel`、`agent_centric`、`ground_plane`。
- `src/serving/coordinates.py` 提供 homography 像素到地面坐标映射。

下一步：

1. 为自采固定机位视频补充相机标定或手工 homography。
2. 对比 pixel 输出和 ground-plane 输出的稳定性。
3. 文档中持续避免把未标定像素轨迹解释为米制轨迹。

验收：

- 无标定时只输出 `pixel`。
- 有标定时 `ground_plane` 输出可用于近似风险距离分析。

## 阶段 6：运行接口与系统接入

已落地：

- `MotionPredictionPipeline` 封装 tracker、模型推理和统一输出。
- `scripts/predict_from_frames.py` 可从标准化 frames JSONL 输出 prediction JSONL。
- prediction summary 已包含 `num_tracks`、`prediction_status_counts`、`ok_ratio` 和 `no_predict_ratio`。

下一步：

1. 给上游检测系统定义最小回调样例。
2. 增加长视频流式运行测试。
3. 在服务接口上补充性能统计：FPS、平均活跃 track 数、no-predict 比例。

验收：

- 项目既能命令行离线运行，也能作为 Python 包被上游系统调用。
