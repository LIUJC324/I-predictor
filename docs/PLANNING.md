# 下一阶段计划

更新时间：2026-07-11

当前项目已经具备标准化数据结构、多后端 tracker、`TransformerFusionPredictor`、KITTI/公开视频像素域 checkpoint、baseline comparison 和诊断视频链路。后续按完整可运行、可复现、可评估、可部署接入的智驾场景人车轨迹预测系统推进，不以轻量演示为终点。

## 阶段 1：工程可运行性固化

已落地：

- `requirements.txt` 作为环境安装入口。
- `scripts/health_check.py --profile core` 覆盖编译和 smoke。
- `scripts/health_check.py --profile full` 覆盖 checkpoint registry、artifact audit、baseline comparison、serving regression、single-stream stability 和 multi-stream stability。
- `configs/checkpoint_registry.yaml` 固化权重 SHA-256、模型/数据契约、适配 tracker、阈值、生命周期和显式 fallback。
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

当前结果：

1. `public_video_v2` 已冻结为 `simple_iou` 历史版本。
2. `public_video_v2_bytetrack` 已从既有 frames 派生，manifest 记录源配置、frames 哈希和 tracker 参数。
3. 新 split 为 train `10649`、val `975`、test `2038`，val/test 均覆盖 `car` 与 `person`。
4. 6 epoch 短轮微调在 test FDE 上改善约 `4.17%`，但夜间 val 小幅退化，因此保留双 checkpoint 回退。
5. 后续继续记录数据域、坐标系、tracker、样本数、配置、指标和命令。

版本边界：`public_video_v2_bytetrack` 与 `run_20260710_201437` 早于实例级 ID 契约，当前只作为历史候选和回归资产；下一数据阶段必须新建 idsafe 版本，不得原地覆盖。

验收：

- 每个结果都能追溯到 `configs/`、checkpoint、数据版本和输出目录。
- 最终结论不依赖随机划分或单段视频。

## 阶段 3：跟踪鲁棒性增强

已落地：

- `tracker_type: simple_iou | sort_like | byte_track`。
- `sort_like` 使用常速度预测框、中心距离门控和低置信二阶段匹配。
- 诊断统计包含短轨迹比例、bbox 占比、速度跳变和 ID switch proxy。
- `scripts/run_tracker_ab.py` 可在既有诊断 `frames.jsonl` 上自动生成 tracker A/B 报告。
- `byte_track` 按类别独立运行，避免人车 ID 互换，并将内部轨迹映射为项目级唯一 ID。
- ByteTrack 内部 ID 已改为 tracker 实例私有，避免 Ultralytics 全局计数在多摄像头/多类别实例间互相重置。
- `scripts/tune_tracker_lifecycle.py` 支持 `--candidate` 增量复验；类别隔离 `byte_track_default` 已通过 public-v2 固定选择规则。
- `simple_iou` 已提供默认关闭的中心距离 fallback 实验入口，参数为 `center_fallback_distance`、`center_fallback_min_iou`、`center_fallback_max_speed`、`center_fallback_max_scale_ratio` 和 `center_fallback_min_velocity_cosine`。当前 public-v2 调参显示，未门控版本会显著放大速度跳变；加入速度、尺度和运动方向门控后仍无法同时满足短轨迹改善与 ID 稳定，因此不进入默认配置。

下一步：

1. 保留 `simple_iou` 作为历史 baseline，不再继续放宽 center fallback。
2. 新数据版本和 serving 首选 `byte_track`，但继续保留 tracker 可配置与回退能力。
3. session 隔离、乱序拒绝、非法输入校验和异常恢复已进入核心 serving 契约。
4. 5 session / 2250 帧单流门禁和三路 / 1956 帧并发门禁均已通过；共享模型、容量控制与故障隔离已落地。
5. 三流正式门禁包含真实 frame-order 故障注入、目标流恢复、跨流 reset 隔离、逐流两轮签名和静默 runtime 身份快照。

验收：

- 同一模型下，夜间和拥挤场景短轨迹比例下降。
- `velocity_jump_count` 和 `id_switch_proxy_count` 不高于 `simple_iou`。

## 阶段 4：预测模型实用性增强

已落地：

- `TrajectoryPrediction` 增加 `coordinate_frame`、`prediction_status`、`history_points` 和 `quality_diagnostics`。
- `src/serving/` 支持低质量输入输出 no-predict 状态，而不是盲目输出轨迹。
- `scripts/calibrate_uncertainty_threshold.py` 可在验证集上统计 uncertainty 与 ADE/FDE 的关系。
- 当前 public-v2 推荐 `max_mean_uncertainty≈43.22`，保留率约 75%，拒绝样本 FDE 明显更高。
- ByteTrack 候选 profile 使用独立校准阈值 `max_mean_uncertainty≈51.1550`，正式 serving 不再从调用参数重复维护该值。
- `scripts/eval_scene_slices.py` 可按类别、session、场景标签和质量切片输出 ADE/FDE 与常速度 baseline。

下一步：

1. 按 checkpoint profile 在更多诊断视频上验证阈值的误拒绝和漏拒绝情况。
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

1. 为 license 清晰的固定机位公开视频补充可复现的手工 homography 对应点或公开标定参数。
2. 对比 pixel 输出和 ground-plane 输出的稳定性。
3. 文档中持续避免把未标定像素轨迹解释为米制轨迹。

验收：

- 无标定时只输出 `pixel`。
- 有标定时 `ground_plane` 输出可用于近似风险距离分析。

## 阶段 6：运行接口与系统接入

已落地：

- `MotionPredictionPipeline` 封装 tracker、模型推理和统一输出。
- `PredictionModelRuntime` 与 `MultiStreamPredictionService` 支持单模型服务多路独立 tracker，并输出服务级和逐流统计。
- `scripts/predict_from_frames.py` 可从标准化 frames JSONL 输出 prediction JSONL。
- prediction summary 已包含 `num_tracks`、`prediction_status_counts`、`ok_ratio` 和 `no_predict_ratio`。

下一步：

1. 给上游检测系统定义最小回调样例。
2. 将三路门禁扩展到更长持续运行，建立 CPU/GPU 条件下的并发资源预算。
3. 评估跨流 batch inference，在保持故障隔离的前提下提升高并发吞吐。

验收：

- 项目既能命令行离线运行，也能作为 Python 包被上游系统调用。
