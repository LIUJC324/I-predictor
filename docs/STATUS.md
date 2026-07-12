# 当前状态

更新时间：2026-07-11

## 已完成

1. 建立了独立的人车轨迹预测仓库，核心代码位于 `src/`，运行脚本位于 `scripts/`。
2. 统一了检测帧、轨迹观测和 motion sample 的 JSONL 数据结构。
3. 实现了轻量 `SimpleTrackManager`，可从检测框生成 `track_id`、速度、track age、miss streak、bbox area ratio、速度跳变等质量特征。
4. 实现并训练了当前主干 `TransformerFusionPredictor`。
5. 建立了 KITTI 像素域 checkpoint 和 target-domain public-video 微调 checkpoint。
6. 建立了固定诊断集：白天道路、夜间道路、拥挤人车混行 3 段公开视频。
7. 建立了模型 vs 常速度 baseline 的固定评估配置。
8. 建立了三路 A/B 视频渲染：历史轨迹、常速度预测、KITTI checkpoint、target-domain checkpoint。
9. 建立了项目级健康检查脚本 `scripts/health_check.py`，区分无外部数据的 `core` 检查和本机完整回归的 `full` 检查。
10. 新增可选 `sort_like` tracker，与默认 `simple_iou` 保持同一输出结构，便于跟踪鲁棒性 A/B。
11. 新增 `src/serving/` 推理管线和 `scripts/predict_from_frames.py`，可从标准化检测帧输出统一预测 JSONL。
12. 新增 `scripts/run_tracker_ab.py`，可在固定诊断集既有 `frames.jsonl` 上比较 `simple_iou`、`sort_like` 与 `byte_track`，不重跑 YOLO、不改 checkpoint。
13. 固化目标域 session 级 train/val/test 划分，新增 `configs/target_domain_finetune_session_split.yaml`。
14. 新增 `scripts/calibrate_uncertainty_threshold.py`，用于在验证集上标定 serving no-predict 的不确定度阈值。
15. 新增 `configs/public_video_v2.yaml` 和 `scripts/build_public_video_pack.py`，在无自采条件下固定公开视频来源、license、用途和场景标签。
16. 新增 `scripts/eval_scene_slices.py`，可按类别、session、公开视频场景标签和质量切片输出 ADE/FDE 与常速度 baseline 对比。
17. 新增 `scripts/tune_tracker_lifecycle.py`，可在 public-v2 既有 `frames.jsonl` 上比较固定 tracker lifecycle 候选，并记录 serving `prediction_status_counts`。
18. 新增 `scripts/generate_acceptance_report.py`，可从已有 health check、baseline、public-v2 split、tracker tuning、checkpoint 和文档产物生成验收就绪报告。
19. 新增 `scripts/export_manual_review_cases.py`，可从预测 JSONL 中导出结构化人工核验样本清单，覆盖 no-predict、高风险 ok 预测和不同 session。
20. 新增 `scripts/render_manual_review_sheet.py`，可将人工核验样本渲染为自包含 HTML，显示历史/预测轨迹和 source video 时间点链接。
21. 新增 `scripts/summarize_manual_review_results.py`，可在组员回填人工标签后汇总 reviewed ratio、标签分布、非法标签数和 critical error 比例。
22. 新增类别隔离的 `ByteTrackManager`，贯通数据构建、诊断、serving、CLI 和 smoke；`tune_tracker_lifecycle.py` 支持 `--candidate` 增量复验。
23. 新增 `build_derived_motion_pack.py` 和版本化 ByteTrack recipe，可从冻结 frames 派生独立数据包，记录 SHA-256、来源和逐 clip 诊断，并阻止原地覆盖历史包。
24. serving 核心新增 `StreamLifecycle`：隔离 session、拒绝乱序与非法帧、处理异常后恢复干净状态，并输出有界运行统计；新增重复 session 内存/吞吐门禁。
25. 新增 checkpoint 注册表、SHA-256/配置契约审计和显式 profile fallback；正式 ByteTrack serving 与稳定性门禁禁止候选权重静默回退。
26. 新增共享 `PredictionModelRuntime` 和 `MultiStreamPredictionService`：单模型服务多路独立 tracker，支持同流串行、跨流并发、容量限制、空闲回收、首帧失败回收和故障隔离。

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

新增鲁棒性检查结果：

- Session split: train `7711`、val `234`、test `1453`，划分 manifest 位于 `datasets/motion_samples/open_mixkit_pack/splits/motion_samples_split_manifest.json`。
- Tracker A/B: `byte_track` 在三段诊断视频上显著减少碎片 track 并提高样本数；局部场景仍有少量 jump/proxy 增长，最终采用 public-v2 四段固定门禁判定。
- Uncertainty calibration: 推荐 `max_mean_uncertainty=57.9563`，保留率 `75.02%`，保留样本 FDE `12.8281`，拒绝样本 FDE `20.4892`。
- Public-video v2: 配置 10 段 Mixkit 素材，9 段进入 train/val/test，`mixkit_40917_junction_movement` 保留为 `qualitative_only`；split 为 train `10564`、val `917`、test `1967`，val/test 均包含 `car` 和 `person`。
- Public-video v2 baseline: 当前 target-domain v1 checkpoint 在 v2 val 上 FDE `16.5411`，常速度 baseline FDE `67.8662`，KITTI checkpoint FDE `38.2870`。
- Public-video v2 uncertainty: 推荐 `max_mean_uncertainty=43.215626`，保留率 `75.14%`，保留样本 FDE `15.1080`，拒绝样本 FDE `20.9225`。
- Public-video v2 test: 当前 target-domain v1 checkpoint 在 v2 test 上 FDE `13.5914`，常速度 baseline FDE `45.9557`。
- Tracker lifecycle tuning: 实例级 ID 隔离的 `byte_track_default` 已通过固定规则；拥挤横穿 `history_too_short` 相对下降约 `56.54%`，总样本增加约 `6.03%`，velocity jump 下降约 `56.25%`，ID switch proxy 下降约 `51.20%`。
- ByteTrack data version: `public_video_v2_bytetrack` 已生成 `13662` 条样本，split 为 train `10649`、val `975`、test `2038`，val/test 均包含 `car` 和 `person`；源配置与 frames 哈希写入 manifest。
- ByteTrack short finetune: `run_20260710_201437` 在新 val 上 FDE `23.0342`（常速度 `69.9091`），在独立 test 上 FDE 从微调前 `12.9910` 降至 `12.4488`；拥挤和低光 test 改善，夜间 val 小幅退化。
- ByteTrack uncertainty: 新 checkpoint 推荐 `max_mean_uncertainty=51.1550`，val 保留率 `84.92%`，保留样本 FDE `21.8797`，拒绝样本 FDE `29.4175`。
- Center fallback tuning: 已为 `simple_iou` 增加默认关闭的 `center_fallback_distance` / `center_fallback_min_iou` / `center_fallback_max_speed` / `center_fallback_max_scale_ratio` / `center_fallback_min_velocity_cosine` 实验入口。`simple_iou_center_120/180/240` 可让拥挤横穿 `history_too_short` 分别下降约 `27.97%`、`40.81%`、`49.38%`，但 velocity jump 分别恶化约 `1631%`、`3413%`、`4725%`，因此不采纳为默认配置。
- Gated center fallback tuning: `simple_iou_center_120_gated_strict` 可让拥挤横穿 `history_too_short` 下降约 `7.72%`，且 velocity jump 不恶化；`simple_iou_center_180_gated_strict` 下降约 `9.49%`，velocity jump 也不恶化。但两者 ID switch proxy 分别恶化约 `25.43%`、`27.84%`，仍不满足固定验收规则。
- Motion-consistent fallback tuning: `simple_iou_center_120_motion_consistent` 将 ID switch proxy 恶化降至约 `16.49%`，`simple_iou_center_180_motion_consistent` 降至约 `19.59%`，但拥挤横穿 `history_too_short` 仅下降约 `3.23%`、`3.47%`，仍不满足固定验收规则。
- Serving 回归: 新 checkpoint 与阈值 `51.1550` 在拥挤横穿、低光隧道和白天人车混行上的 `ok_ratio` 分别约为 `50.98%`、`88.39%`、`66.63%`；输出 schema 与现有 serving 保持兼容。
- Stream contract: 跨 session 自动 reset 后 track age 回到 `1`；重复/倒退 index 或 timestamp 在 tracker 更新前抛出 `FrameOrderError`，处理失败会自动清空 tracker 与流位置并允许重试。
- Checkpoint registry: `stable_general_pixel`、`bytetrack_public_v2`、`kitti_offline` 三个 profile 均通过权重哈希与模型/数据契约审计；正式 ByteTrack 回归选中 `public_v2_bytetrack_20260710`，`fallback_used=false`。
- Stream stability: `2250/2250` 帧，本机最近复验约 `130-135 FPS`，RSS 峰值增长低于 `1 MB`、GPU 峰值增长约 `0.35 MB`、session reset `4`、最大活跃轨迹 `10`。
- Multi-stream stability: 三路视频两轮共 `1956/1956` 帧，门禁要求 active/max-active 流数均为 `3`、worker 数不少于预期流数且活跃轨迹总量受限；故意注入的 `1` 次 `FrameOrderError(code=frame_order)` 已由目标流成功重试、peer 成功和 reset 不变证据完整核销，故 `failed_updates=fault_injections=isolated_faults=fault_recoveries=1`、`unexpected_errors=0`。聚合签名和逐流 SHA-256 签名均跨两轮一致，service 与三路共享唯一 runtime ID，最终 quiescent 快照 `active_operations=0`；最近复验约 `28.14 FPS`，RSS/GPU 峰值增长约 `6.73/0.40 MB`。
- Manual review packet: 已从 `mixkit_4401_crosswalk_crowd`、`mixkit_4442_times_square_sunny`、`mixkit_2026_dark_tunnel` 的预测 JSONL 导出 60 个核验样本；其中 `prediction_status` 为 `high_uncertainty` 的 20 个、`ok` 的 40 个，后续需要人工回填标签和备注。
- Manual review sheet: 已生成 `outputs/diagnostics/manual_review_sheet.html`，可离线查看 60 个核验样本的历史轨迹和预测轨迹。
- Manual review summary: 当前 `outputs/diagnostics/manual_review_summary.json` 为 `pending`，`reviewed_cases=0/60`、`invalid_label_count=0`；脚本链路已具备，等待人工回填后生成可信度统计。
- Unit tests: 当前覆盖 tracker fallback、ByteTrack 连续性/遮挡恢复/类别隔离、人工核验和 health check；core smoke 同时验证三种 tracker 能生成样本。

## 当前可展示内容

- `python scripts/health_check.py --profile core`：基础链路、脚本编译和 smoke 自检。
- `py -3.11 scripts/generate_acceptance_report.py`：汇总当前验收证据、风险和下一步。
- `python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto`：指标复现。
- `python scripts/run_tracker_ab.py --config configs/diagnostic_set.yaml`：固定诊断集 tracker A/B。
- `python scripts/tune_tracker_lifecycle.py --config configs/public_video_v2.yaml --checkpoint outputs/train_runs/run_20260624_010107/best.pt --max-mean-uncertainty 43.215626 --device auto`：public-v2 tracker lifecycle 调参。
- `python scripts/calibrate_uncertainty_threshold.py --config configs/target_domain_finetune.yaml --checkpoint outputs/train_runs/run_20260624_010107/best.pt --device auto`：不确定度阈值校准。
- `python scripts/build_public_video_pack.py --config configs/public_video_v2.yaml --dry-run`：检查下一版公开视频包构建命令。
- `python scripts/build_derived_motion_pack.py --config configs/public_video_v2_bytetrack.yaml --dry-run`：检查并派生独立 ByteTrack 数据版本。
- `python scripts/eval_scene_slices.py --config <config> --checkpoint <best.pt> --pack-config configs/public_video_v2.yaml --device auto`：分场景指标回归。
- `python scripts/predict_from_frames.py --frames <frames.jsonl> --checkpoint-profile bytetrack_public_v2 --output <predictions.jsonl>`：经注册表校验的统一推理输出。
- `python scripts/audit_checkpoint_registry.py --registry configs/checkpoint_registry.yaml`：审计全部发布 profile 的哈希、契约和 fallback 结果。
- `python scripts/run_stream_stability_test.py --config configs/stream_stability_public_v2_bytetrack.yaml`：重复 session 内存、吞吐与状态边界门禁。
- `python scripts/run_multistream_stability_test.py --config configs/multistream_stability_public_v2_bytetrack.yaml`：三路共享模型的并发、资源和故障隔离门禁。
- `python scripts/export_manual_review_cases.py --predictions <predictions.jsonl> --limit 60 --per-session-limit 20 --per-reason-limit 20`：导出人工核验样本清单。
- `python scripts/render_manual_review_sheet.py --cases-json outputs/diagnostics/manual_review_cases.json`：生成 HTML 可视化核验清单。
- `python scripts/summarize_manual_review_results.py --review-csv outputs/diagnostics/manual_review_cases.csv`：汇总人工核验结果。
- `python scripts/render_diagnostic_ab_videos.py --config configs/diagnostic_set.yaml`：生成三段 A/B 效果视频。
- `outputs/effect_videos/diagnostic_ab/`：当前展示视频输出目录。

## 当前主要问题

1. ByteTrack 已通过 proxy 门禁，但白天人车混行场景的局部 velocity jump 与 ID switch proxy 仍需人工复核。
2. 公开视频伪标签不等于人工真值；当前 60 条人工核验尚未回填。
3. ByteTrack 数据版已经建立，但短轮微调收益有限，夜间 val FDE 小幅退化，旧 checkpoint 仍需保留为回退。
4. 像素域轨迹没有相机标定，不应解释为真实世界米制轨迹。
5. 当前多流门禁固定为三路、两轮且模型 forward 串行保护；它证明状态隔离和证据闭环，不是生产并发压力或安全认证。更高并发、跨流 batching 和更长持续运行仍需后续压测。

## 下一步优先级

1. 完成 60 条人工核验，重点复核白天混行中的局部 ID switch、夜间 val 退化和错误预测。
2. 将多流门禁扩展到更长持续运行并评估跨流 batch inference，形成不同 GPU/CPU 条件下的资源预算。
3. 为有标定参数的公开视频补地面坐标回归样例，验证像素到 ground-plane 的边界。
4. 在工程门禁稳定后，再推进邻居交互和多假设输出。
