# 测试与展示

本页记录当前项目的最小验证、指标回归和视频展示检查。所有命令默认在仓库根目录执行。

## 0. 发布环境与资产

```powershell
py -3.11 -m src.preflight --constraints constraints/research_prototype_py311.txt
py -3.11 scripts/verify_release_assets.py --scope minimal
py -3.11 scripts/verify_release_assets.py --scope serving_demo
py -3.11 scripts/verify_release_assets.py --scope strict
```

环境 preflight 要求 CPython 3.11 和精确直接依赖；PyTorch 只允许 accelerator local suffix 不同。资产验证按 scope 检查路径、size 和 SHA-256，严格清单当前为 20 项。

新增发布/接入边界测试：

```powershell
py -3.11 -m unittest `
  tests.test_release_preflight `
  tests.test_release_assets `
  tests.test_packaging_metadata `
  tests.test_serving_features `
  tests.test_homography_calibration `
  tests.test_integration_adapter `
  tests.test_research_release `
  tests.test_research_demo
```

## 1. 项目健康检查

新环境或每轮改动后优先运行：

```powershell
python scripts/health_check.py --profile core
```

验证内容：

- `src/` 和 `scripts/` 可编译。
- `tests/` 中的单元测试通过。
- smoke pipeline 可生成标准帧、motion samples，并跑通模型 forward。
- `simple_iou`、`sort_like` 和类别隔离 `byte_track` 都能在最小样本上生成结果。

本机已经具备诊断集、checkpoint 和输出目录时运行完整回归：

```powershell
python scripts/health_check.py --profile full --device auto
```

正式验收追加 `--strict`，并单独复现 serving 门禁：

```powershell
python scripts/health_check.py --profile full --strict --device auto
python scripts/audit_checkpoint_registry.py --registry configs/checkpoint_registry.yaml
python scripts/run_serving_regression_suite.py --config configs/serving_regression_public_v2_bytetrack.yaml
python scripts/run_multistream_stability_test.py --config configs/multistream_stability_public_v2_bytetrack.yaml
```

checkpoint 审计会逐 profile 校验 SHA-256、模型/数据契约、坐标系、tracker 兼容性和 fallback 结果。serving 报告还会检查三场景的 `ok_ratio`、`no_predict_ratio`、端到端 FPS、未来步数、no-predict 空轨迹语义和质量字段完整性；正式 ByteTrack 门禁要求 `checkpoint_id=public_v2_bytetrack_20260710` 且 `fallback_used=false`。

流式生命周期与持续运行：

```powershell
python -m unittest tests.test_serving_runtime tests.test_serving_pipeline_lifecycle
python scripts/run_stream_stability_test.py --config configs/stream_stability_public_v2_bytetrack.yaml
```

检查 session 变化是否自动 reset、乱序帧是否在 tracker 前拒绝、处理失败后是否可重试；稳定性报告要求全部帧处理、拒绝/失败为 0，并满足 RSS/GPU 增长、FPS 和最大活跃轨迹门禁。

多流并发与共享模型：

```powershell
python -m unittest tests.test_multistream_serving tests.test_multistream_stability
python scripts/run_multistream_stability_test.py --config configs/multistream_stability_public_v2_bytetrack.yaml --device auto
```

正式报告要求 `active_streams == max_active_streams == expected_streams`、`worker_threads >= expected_streams`，最大活跃轨迹总量不超过配置上限，elapsed/FPS/RSS/GPU 数值均为有限值。聚合 `cycle_signatures` 必须跨 cycle 一致，每路在每个 cycle 还必须有合法 SHA-256 签名，且同一路签名跨 cycle 一致；`runtime_instance_ids` 必须恰好包含一个非空值，并与 service 及全部逐流 runtime ID 一致。最终证据必须来自 `snapshot_mode=quiescent` 的快照，顶层与 `service_runtime` 的身份和起止时间逐项一致，时间有效且 `active_operations=0`。

门禁会在已建立历史的目标流中故意重复一次已接收帧，要求观察到 `FrameOrderError(code=frame_order)`，目标流正确帧重试成功、其他流成功且 reset 计数不变。因此正式报告预期 `failed_updates == fault_injections == isolated_faults == fault_recoveries == 1`，同时 `unexpected_errors=0`、forward inference failure 和容量拒绝为 `0`。当前共享 runtime 仍用锁串行执行 model forward；这个门禁验证状态隔离、证据完整性和有界资源，不代表生产并发压力或安全认证。

完整回归会额外运行 checkpoint registry audit、artifact audit、baseline comparison、serving regression、single-stream stability 和 multi-stream stability。
Windows 多 Python 环境下，若默认 `python` 缺少 PyTorch，请使用 `py -3.11 scripts/health_check.py --profile full --device auto`。

生成当前验收就绪汇总：

```powershell
py -3.11 scripts/generate_acceptance_report.py
```

输出：
- `outputs/diagnostics/acceptance_report.json`
- `outputs/diagnostics/acceptance_report.md`

报告状态为 `ready_with_warnings` 表示工程闭环和关键指标证据齐全，但仍保留公开视频伪标签、未标定像素坐标和拥挤 tracker 风险；这不是生产安全验收通过。若已导出人工核验清单，报告会额外检查 `outputs/diagnostics/manual_review_cases.json` 和 `outputs/diagnostics/manual_review_summary.json`。multi-stream acceptance 会独立复核逐流签名、预期故障核销、共享 runtime 身份与 quiescent 快照，不直接信任 runner 自报的 `status=pass`。

## 2. 基础链路烟测

```powershell
python scripts/smoke_test_pipeline.py
```

验证内容：

- 模拟检测输入可转换为 `FrameDetections`。
- 三种 tracker 均可生成轨迹、速度和质量特征；ByteTrack smoke 同时验证 `lap` 依赖可用。
- `build_motion_prediction_dataset.py` 可生成 `history/future` motion samples。
- 模型 forward shape 正常。

输出：

- `outputs/smoke_tests/smoke_test_summary.json`
- `outputs/smoke_tests/latest_frames.jsonl`
- `outputs/smoke_tests/motion_samples.jsonl`

## 3. 诊断集构建

```powershell
python scripts/build_diagnostic_set.py --config configs/diagnostic_set.yaml
```

验证内容：

- 3 段固定公开视频能被 YOLO 读取并生成 `frames.jsonl`。
- 同一套 bbox/track/速度过滤参数能用于样本生成。
- manifest 中记录命令、帧数、样本数、FPS、track 统计。

输出：

- `outputs/diagnostics/public_video_v1/diagnostic_manifest.json`
- 每段视频目录下的 `frames.jsonl`、`motion_samples.jsonl`、`source_note.txt`

## 4. Session Split 检查

正式训练前用 session 级划分，避免同一视频轨迹同时出现在训练和验证：

```powershell
python scripts/split_motion_samples.py `
  --input datasets/motion_samples/open_mixkit_pack/merged_motion_samples_occlproxy.jsonl `
  --output-dir datasets/motion_samples/open_mixkit_pack/splits
```

检查 `*_split_manifest.json`：

- train/val/test 的 session 不重叠。
- 每个 split 都有样本。
- 类别分布和 history/future 长度符合预期。

当前固定划分结果：

- train: `7711`
- val: `234`
- test: `1453`
- 配置入口：`configs/target_domain_finetune_session_split.yaml`

`public_video_v2` 使用配置中的 `usage` 固定 session 归属：

```powershell
python scripts/split_motion_samples.py `
  --input datasets/motion_samples/public_video_v2/merged_motion_samples.jsonl `
  --output-dir datasets/motion_samples/public_video_v2/splits `
  --pack-config configs/public_video_v2.yaml
```

当前 public-v2 固定划分结果：

- train: `10564`
- val: `917`
- test: `1967`
- test 有效 session: `mixkit_2026_dark_tunnel`、`mixkit_4442_times_square_sunny`
- `mixkit_40917_junction_movement` 保留为 `qualitative_only`，不进入合并样本。

## 5. Artifact Audit

```powershell
python scripts/audit_prediction_artifacts.py `
  --config configs/diagnostic_set.yaml `
  --output-json outputs/diagnostics/artifact_audit.json `
  --output-md outputs/diagnostics/artifact_audit.md
```

检查内容：

- 诊断视频和样本是否存在。
- `history/future` 长度是否匹配配置。
- checkpoint 是否能加载。
- checkpoint 的 `future_steps`、`agent_centric`、质量特征 schema 是否与诊断集说明一致。

当前期望：无 warning。

## 6. Baseline Comparison

```powershell
python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto
```

输出：

- `outputs/diagnostics/baseline_comparison.json`
- `outputs/diagnostics/baseline_comparison.md`

当前关键结果：

- target-domain checkpoint FDE: `14.9319`
- constant-velocity FDE: `64.6539`
- FDE gain: `49.7219`

public-v2 数据包构建后运行：

```powershell
python scripts/run_baseline_comparison.py --config configs/baseline_comparison_public_v2.yaml --device auto
```

从冻结 frames 派生 ByteTrack 数据版本并划分：

```powershell
python scripts/build_derived_motion_pack.py --config configs/public_video_v2_bytetrack.yaml --dry-run
python scripts/build_derived_motion_pack.py --config configs/public_video_v2_bytetrack.yaml
python scripts/split_motion_samples.py `
  --input datasets\motion_samples\public_video_v2_bytetrack\merged_motion_samples.jsonl `
  --output-dir datasets\motion_samples\public_video_v2_bytetrack\splits `
  --pack-config configs\public_video_v2.yaml
```

检查 `manifest.json` 中 `source_pack.config_sha256`、每段 `frames_sha256`、`tracker_type=byte_track` 和 split 类别分布。目标目录不得等于或位于源目录之下。
`build_samples()` 会按 session 复用同一输入契约；重复/倒退的 frame index 或 timestamp、非法 bbox 和非有限数值必须直接报错，不得生成异常速度伪标签。

## 7. 统一预测输出

```powershell
python scripts/predict_from_frames.py `
  --frames outputs/diagnostics/public_video_v1/day_highway/frames.jsonl `
  --checkpoint outputs/train_runs/run_20260624_010107/best.pt `
  --output outputs/diagnostics/day_highway_predictions.jsonl `
  --coordinate-frame pixel `
  --tracker-type sort_like `
  --device auto
```

检查内容：

- 输出 JSONL 中每行包含 `coordinate_frame`、`prediction_status`、`future_points`、`uncertainty` 和 `quality_diagnostics`。
- 低质量轨迹应输出 `history_too_short`、`track_too_young`、`large_bbox`、`velocity_jump` 或 `high_uncertainty`，而不是强行输出预测线。
- 若使用 `--coordinate-frame ground_plane`，必须传入 9 个数的 `--homography`。
- 命令行 summary 应包含 `num_tracks`、`prediction_status_counts`、`ok_ratio` 和 `no_predict_ratio`。

当前 day_highway sort_like 回归结果：`num_tracks=93`、`ok_ratio=0.6667`、`no_predict_ratio=0.3333`。

## 8. 三路 A/B 视频

```powershell
python scripts/render_diagnostic_ab_videos.py --config configs/diagnostic_set.yaml
```

输出目录：

- `outputs/effect_videos/diagnostic_ab/`

视频颜色约定：

- 白色：历史轨迹
- 青色：常速度 baseline
- 橙色：KITTI checkpoint
- 绿色：target-domain checkpoint

每个视频旁边会生成 `*.diagnostics.json`，记录 track 数、短轨迹比例、最大 bbox 占比、大框跳过次数和速度跳变次数。

## 9. Tracker A/B 检查

只改变 tracker 类型，其他参数保持一致：

```powershell
python scripts/run_tracker_ab.py --config configs/diagnostic_set.yaml
```

输出：

- `outputs/diagnostics/tracker_ab/tracker_ab.json`
- `outputs/diagnostics/tracker_ab/tracker_ab.md`

对比重点：

- track 数和短轨迹比例是否下降。
- `velocity_jump_count` 和 `id_switch_proxy_count` 是否下降。
- 同一 checkpoint 下预测是否更稳定。

当前结论：`sort_like` 未通过固定门禁；`byte_track` 在 diagnostic A/B 中显著减少 track 碎片，正式选择以 public-v2 lifecycle 固定规则为准。

## 10. Tracker Lifecycle 调参

只读取 public-v2 既有 `frames.jsonl`，不重跑 YOLO、不改 checkpoint：

```powershell
python scripts/tune_tracker_lifecycle.py `
  --config configs/public_video_v2.yaml `
  --checkpoint outputs/train_runs/run_20260624_010107/best.pt `
  --max-mean-uncertainty 43.215626 `
  --candidate byte_track_default `
  --device auto
```

输出：

- `outputs/diagnostics/tracker_lifecycle_tuning/tracker_lifecycle_tuning.json`
- `outputs/diagnostics/tracker_lifecycle_tuning/tracker_lifecycle_tuning.md`

当前结论：实例级 ID 隔离的 `byte_track_default` 通过固定选择规则。相对 `simple_iou_baseline`，拥挤横穿 `history_too_short` 下降约 `56.54%`，总样本增加约 `6.03%`，velocity jump 下降约 `56.25%`，ID switch proxy 下降约 `51.20%`。`--candidate` 会自动补入 baseline，适合增量复验。

历史 center fallback 候选仍不采纳：

- `simple_iou_center_120/180/240` 能让拥挤横穿 `history_too_short` 下降约 `27.97%`、`40.81%`、`49.38%`。
- 但三者分别让总体 velocity jump 恶化约 `1631%`、`3413%`、`4725%`，不满足验收规则。
- `simple_iou_center_120_gated_strict` 和 `simple_iou_center_180_gated_strict` 可把 velocity jump 恶化压到 `0%`，但 ID switch proxy 仍分别恶化约 `25.43%` 和 `27.84%`。
- `simple_iou_center_120_motion_consistent` 和 `simple_iou_center_180_motion_consistent` 可进一步降低 ID switch proxy 恶化，但短轨迹改善只有约 `3%`，仍不满足验收规则。
- 因此 `center_fallback_distance`、`center_fallback_min_iou`、`center_fallback_max_speed`、`center_fallback_max_scale_ratio` 和 `center_fallback_min_velocity_cosine` 只作为实验入口，默认仍为禁用状态。

Serving 回归可使用以下三类 clip：

```powershell
python scripts/predict_from_frames.py `
  --frames datasets\motion_samples\public_video_v2\clips\mixkit_4401_crosswalk_crowd\frames.jsonl `
  --checkpoint outputs\train_runs\run_20260624_010107\best.pt `
  --output outputs\diagnostics\serving_regression_crosswalk_byte_track.jsonl `
  --tracker-type byte_track `
  --min-track-age 8 `
  --max-mean-uncertainty 43.215626 `
  --device auto
```

检查 `quality_diagnostics` 中是否包含 `association_score`、`tracker_is_byte_track` 和 track age/miss streak 字段。ByteTrack 必须按类别隔离，测试 `tests/test_byte_track.py` 会阻止 person/car 发生 ID 互换。

## 11. Uncertainty 阈值校准

```powershell
python scripts/calibrate_uncertainty_threshold.py `
  --config configs/target_domain_finetune.yaml `
  --checkpoint outputs/train_runs/run_20260624_010107/best.pt `
  --device auto
```

输出：

- `outputs/diagnostics/uncertainty_calibration.json`
- `outputs/diagnostics/uncertainty_calibration.md`

当前 public-v2 推荐 `max_mean_uncertainty=43.215626`。该阈值只作为 serving no-predict 的初始建议，不改变训练目标或模型结构。

## 12. Public Video V2 构建检查

```powershell
python scripts/build_public_video_pack.py `
  --config configs/public_video_v2.yaml `
  --dry-run `
  --max-frames 12 `
  --device cpu
```

正式构建时去掉 `--dry-run`。构建后检查：

- `datasets/motion_samples/public_video_v2/manifest.json`
- 每段 clip 的 `source_note.txt`
- 每段 clip 的 `diagnostics.json`
- `merged_motion_samples.jsonl`
- split manifest 中 val/test 是否同时覆盖 `car` 与 `person`

## 13. Scene Slice Metrics

```powershell
python scripts/eval_scene_slices.py `
  --config configs/target_domain_finetune_public_v2_session_split.yaml `
  --checkpoint <checkpoint.pt> `
  --pack-config configs/public_video_v2.yaml `
  --split val `
  --device auto
```

正式 test split 回归：

```powershell
python scripts/eval_scene_slices.py `
  --config configs/target_domain_finetune_public_v2_session_split.yaml `
  --checkpoint <checkpoint.pt> `
  --pack-config configs/public_video_v2.yaml `
  --split test `
  --device auto
```

输出：

- `outputs/diagnostics/scene_slice_metrics.json`
- `outputs/diagnostics/scene_slice_metrics.md`

重点检查 `scene:night`、`scene:crowded`、`scene:pedestrian`、`quality:large_bbox`、`quality:low_confidence` 等切片是否仍优于常速度 baseline。

## 14. 人工核验样本清单

从 serving 预测 JSONL 中抽取高风险和多样化样本，供组员人工复核：

```powershell
python scripts/export_manual_review_cases.py `
  --predictions outputs/diagnostics/public_video_v2_4401_predictions.jsonl outputs/diagnostics/public_video_v2_4442_predictions.jsonl outputs/diagnostics/public_video_v2_2026_predictions.jsonl `
  --limit 60 `
  --per-session-limit 20 `
  --per-reason-limit 20
```

输出：

- `outputs/diagnostics/manual_review_cases.json`
- `outputs/diagnostics/manual_review_cases.csv`
- `outputs/diagnostics/manual_review_cases.md`

生成可视化核验 HTML：

```powershell
python scripts/render_manual_review_sheet.py `
  --cases-json outputs/diagnostics/manual_review_cases.json
```

输出：

- `outputs/diagnostics/manual_review_sheet.html`

检查内容：

- 清单应同时包含 no-predict 类样本和 `ok` 预测样本。
- HTML 中蓝色为历史轨迹，红色为模型预测轨迹；无 `future_points` 的 no-predict 样本只显示历史轨迹。
- `reason_counts` 不应被单一原因完全占满；必要时调小 `--per-reason-limit`。
- 人工复核后回填 `manual_label`、`review_status`、`reviewer` 和 `review_notes`。
- `manual_label` 只能使用：`correct`、`acceptable`、`minor_drift`、`wrong_direction`、`large_drift`、`false_positive_track`、`bad_no_predict`、`unsafe_prediction`、`unclear`。

回填后汇总结果：

```powershell
python scripts/summarize_manual_review_results.py `
  --review-csv outputs/diagnostics/manual_review_cases.csv
```

输出：

- `outputs/diagnostics/manual_review_summary.json`
- `outputs/diagnostics/manual_review_summary.md`

检查内容：

- `status=complete` 表示已达到 `--min-reviewed-cases` 和 `--min-reviewed-ratio`。
- `status=invalid_labels` 表示存在拼错或未归一化的人工标签，不能作为验收证据。
- `critical_error_count` 和 `critical_error_ratio_reviewed` 用于定位误拒绝、漏拒绝、明显方向错误和近景大框误导案例。
- 当前未人工回填时允许为 `pending`，但不能把它解释为已经完成了人工可信度验证。

## 15. 展示视频人工检查清单

每次展示前至少检查：

1. 视频不是黑屏，叠画文字和轨迹线可见。
2. 近景大框没有画出夸张预测线。
3. 夜间和拥挤场景中短轨迹误触发是否明显。
4. target-domain 绿色轨迹是否整体比 KITTI 橙色轨迹更贴近伪标签趋势。
5. `baseline_comparison.md` 与展示 checkpoint 路径一致。

## 16. 不要误读的内容

- 公开视频伪标签不是人工真值，不能作为安全指标。
- 像素轨迹不是世界坐标，不能直接作为车辆控制轨迹。
- AV2 agent-centric 指标不能直接和像素域视频叠画混用。
