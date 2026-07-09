# 当前状态

更新时间：2026-06-25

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
12. 新增 `scripts/run_tracker_ab.py`，可在固定诊断集既有 `frames.jsonl` 上自动比较 `simple_iou` 与 `sort_like`，不重跑 YOLO、不改 checkpoint。
13. 固化目标域 session 级 train/val/test 划分，新增 `configs/target_domain_finetune_session_split.yaml`。
14. 新增 `scripts/calibrate_uncertainty_threshold.py`，用于在验证集上标定 serving no-predict 的不确定度阈值。
15. 新增 `configs/public_video_v2.yaml` 和 `scripts/build_public_video_pack.py`，在无自采条件下固定公开视频来源、license、用途和场景标签。
16. 新增 `scripts/eval_scene_slices.py`，可按类别、session、公开视频场景标签和质量切片输出 ADE/FDE 与常速度 baseline 对比。
17. 新增 `scripts/tune_tracker_lifecycle.py`，可在 public-v2 既有 `frames.jsonl` 上比较固定 tracker lifecycle 候选，并记录 serving `prediction_status_counts`。
18. 新增 `scripts/generate_acceptance_report.py`，可从已有 health check、baseline、public-v2 split、tracker tuning、checkpoint 和文档产物生成验收就绪报告。
19. 新增 `scripts/export_manual_review_cases.py`，可从预测 JSONL 中导出结构化人工核验样本清单，覆盖 no-predict、高风险 ok 预测和不同 session。
20. 新增 `scripts/render_manual_review_sheet.py`，可将人工核验样本渲染为自包含 HTML，显示历史/预测轨迹和 source video 时间点链接。
21. 新增 `scripts/summarize_manual_review_results.py`，可在组员回填人工标签后汇总 reviewed ratio、标签分布、非法标签数和 critical error 比例。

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
- Tracker A/B: `sort_like` 在 `day_highway` 和 `night_traffic` 上降低短轨迹比例；`crowded_intersection` 的 ID switch proxy 从 `105` 增至 `111`，因此暂不替换默认 tracker。
- Uncertainty calibration: 推荐 `max_mean_uncertainty=57.9563`，保留率 `75.02%`，保留样本 FDE `12.8281`，拒绝样本 FDE `20.4892`。
- Public-video v2: 配置 10 段 Mixkit 素材，9 段进入 train/val/test，`mixkit_40917_junction_movement` 保留为 `qualitative_only`；split 为 train `10564`、val `917`、test `1967`，val/test 均包含 `car` 和 `person`。
- Public-video v2 baseline: 当前 target-domain v1 checkpoint 在 v2 val 上 FDE `16.5411`，常速度 baseline FDE `67.8662`，KITTI checkpoint FDE `38.2870`。
- Public-video v2 uncertainty: 推荐 `max_mean_uncertainty=43.215626`，保留率 `75.14%`，保留样本 FDE `15.1080`，拒绝样本 FDE `20.9225`。
- Public-video v2 test: 当前 target-domain v1 checkpoint 在 v2 test 上 FDE `13.5914`，常速度 baseline FDE `45.9557`。
- Tracker lifecycle tuning: 没有候选参数满足固定规则；`simple_iou_looser_iou` 仅让拥挤横穿 `history_too_short` 下降约 `6.18%`，但 velocity jump 增加 `225%`、ID switch proxy 增加约 `20.96%`。
- Center fallback tuning: 已为 `simple_iou` 增加默认关闭的 `center_fallback_distance` / `center_fallback_min_iou` / `center_fallback_max_speed` / `center_fallback_max_scale_ratio` / `center_fallback_min_velocity_cosine` 实验入口。`simple_iou_center_120/180/240` 可让拥挤横穿 `history_too_short` 分别下降约 `27.97%`、`40.81%`、`49.38%`，但 velocity jump 分别恶化约 `1631%`、`3413%`、`4725%`，因此不采纳为默认配置。
- Gated center fallback tuning: `simple_iou_center_120_gated_strict` 可让拥挤横穿 `history_too_short` 下降约 `7.72%`，且 velocity jump 不恶化；`simple_iou_center_180_gated_strict` 下降约 `9.49%`，velocity jump 也不恶化。但两者 ID switch proxy 分别恶化约 `25.43%`、`27.84%`，仍不满足固定验收规则。
- Motion-consistent fallback tuning: `simple_iou_center_120_motion_consistent` 将 ID switch proxy 恶化降至约 `16.49%`，`simple_iou_center_180_motion_consistent` 降至约 `19.59%`，但拥挤横穿 `history_too_short` 仅下降约 `3.23%`、`3.47%`，仍不满足固定验收规则。
- Serving 回归: 已在 `mixkit_4401_crosswalk_crowd`、`mixkit_4442_times_square_sunny`、`mixkit_2026_dark_tunnel` 上确认 `prediction_status_counts`、`ok_ratio/no_predict_ratio`、`coordinate_frame` 和 `quality_diagnostics.association_*` 字段稳定输出；带 gated fallback 的 crosswalk 回归也已跑通。
- Manual review packet: 已从 `mixkit_4401_crosswalk_crowd`、`mixkit_4442_times_square_sunny`、`mixkit_2026_dark_tunnel` 的预测 JSONL 导出 60 个核验样本；其中 `prediction_status` 为 `high_uncertainty` 的 20 个、`ok` 的 40 个，后续需要人工回填标签和备注。
- Manual review sheet: 已生成 `outputs/diagnostics/manual_review_sheet.html`，可离线查看 60 个核验样本的历史轨迹和预测轨迹。
- Manual review summary: 当前 `outputs/diagnostics/manual_review_summary.json` 为 `pending`，`reviewed_cases=0/60`、`invalid_label_count=0`；脚本链路已具备，等待人工回填后生成可信度统计。
- Unit tests: 新增 `tests/`，覆盖 tracker fallback 速度/尺度门控和 `health_check` 测试发现；`health_check --profile core` 现在包含编译、unit tests 和 smoke 三项检查。

## 当前可展示内容

- `python scripts/health_check.py --profile core`：基础链路、脚本编译和 smoke 自检。
- `py -3.11 scripts/generate_acceptance_report.py`：汇总当前验收证据、风险和下一步。
- `python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto`：指标复现。
- `python scripts/run_tracker_ab.py --config configs/diagnostic_set.yaml`：固定诊断集 tracker A/B。
- `python scripts/tune_tracker_lifecycle.py --config configs/public_video_v2.yaml --checkpoint outputs/train_runs/run_20260624_010107/best.pt --max-mean-uncertainty 43.215626 --device auto`：public-v2 tracker lifecycle 调参。
- `python scripts/calibrate_uncertainty_threshold.py --config configs/target_domain_finetune.yaml --checkpoint outputs/train_runs/run_20260624_010107/best.pt --device auto`：不确定度阈值校准。
- `python scripts/build_public_video_pack.py --config configs/public_video_v2.yaml --dry-run`：检查下一版公开视频包构建命令。
- `python scripts/eval_scene_slices.py --config <config> --checkpoint <best.pt> --pack-config configs/public_video_v2.yaml --device auto`：分场景指标回归。
- `python scripts/predict_from_frames.py --frames <frames.jsonl> --checkpoint <best.pt> --output <predictions.jsonl>`：统一推理输出。
- `python scripts/export_manual_review_cases.py --predictions <predictions.jsonl> --limit 60 --per-session-limit 20 --per-reason-limit 20`：导出人工核验样本清单。
- `python scripts/render_manual_review_sheet.py --cases-json outputs/diagnostics/manual_review_cases.json`：生成 HTML 可视化核验清单。
- `python scripts/summarize_manual_review_results.py --review-csv outputs/diagnostics/manual_review_cases.csv`：汇总人工核验结果。
- `python scripts/render_diagnostic_ab_videos.py --config configs/diagnostic_set.yaml`：生成三段 A/B 效果视频。
- `outputs/effect_videos/diagnostic_ab/`：当前展示视频输出目录。

## 当前主要问题

1. `SimpleTrackManager` 仍是轻量 IoU tracker，拥挤、遮挡、近景大框下容易出现 ID 抖动。
2. 公开视频伪标签不等于人工真值，只适合展示、回归和相对对比；当前已提供人工核验清单导出，但人工标签尚未回填。
3. 像素域轨迹没有相机标定，不应解释为真实世界米制轨迹。
4. 夜间和拥挤场景仍存在短轨迹比例高的问题，当前诊断视频约有一半 track 属于短轨迹。
5. 当前服务接口已可离线推理，但还需要更多真实验证数据和更严格的场景分层指标。

## 下一步优先级

1. 保留 `simple_iou` 默认值，不采用当前 lifecycle、center fallback 或 gated center fallback 候选参数。
2. 针对拥挤横穿场景的下一轮 tracker 改进应优先加入身份一致性约束、遮挡状态建模或外部 ByteTrack/SORT 类 tracker，而不是继续单独放宽中心距离。
3. 先完成 `outputs/diagnostics/manual_review_cases.csv` 的人工回填，形成小规模人工核验结果。
4. 用 `configs/target_domain_finetune_public_v2_session_split.yaml` 做短轮目标域微调，和历史随机划分指标分开记录。
5. 将 `max_mean_uncertainty≈43.22` 作为 public-v2 no-predict 初始候选阈值，在拥挤、白天和低光视频上继续验证误拒绝比例。
6. 在数据和 tracker 稳定后，再考虑轻量邻居上下文或多假设输出头。
