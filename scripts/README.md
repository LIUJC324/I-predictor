# 脚本索引

所有脚本默认从仓库根目录运行。

## 健康检查与诊断闭环

- `health_check.py`：项目级 core/full 验证入口。
- `audit_checkpoint_registry.py`：校验 checkpoint 哈希、模型/数据契约、profile 兼容性和 fallback 结果。
- `generate_acceptance_report.py`：汇总健康检查、baseline、数据划分、tracker、checkpoint、文档、风险和下一步。
- `export_manual_review_cases.py`: export a balanced manual-review packet from prediction JSONL files.
- `render_manual_review_sheet.py`: render manual-review cases into a self-contained HTML sheet.
- `summarize_manual_review_results.py`: summarize filled manual-review CSV labels into acceptance evidence.
- `smoke_test_pipeline.py`: minimal frame -> tracker -> sample -> model-forward smoke test.
- `build_diagnostic_set.py`: rebuild the fixed public-video diagnostic set.
- `audit_prediction_artifacts.py`: check diagnostic artifacts, checkpoints, horizon, and coordinate-domain assumptions.
- `run_baseline_comparison.py`: compare model metrics with constant-velocity baseline.
- `run_tracker_ab.py`: compare `simple_iou`, `sort_like`, and `byte_track` on existing diagnostic `frames.jsonl`.
- `tune_tracker_lifecycle.py`: compare fixed tracker candidates and serving status counts; use repeated `--candidate` for incremental runs.
- `run_serving_regression_suite.py`: execute fixed serving scenarios and fail on schema, status-ratio, future-semantics, required quality values, or FPS regressions.
- `run_stream_stability_test.py`: keep one pipeline alive across repeated sessions and gate RSS/GPU growth, throughput, resets, failures, and active state.
- `run_multistream_stability_test.py`：并发运行三路冻结 frames，校验共享单模型、逐流签名、静默快照、吞吐、内存和真实故障隔离。
- `eval_scene_slices.py`: report ADE/FDE by class, session, scene tag, and quality slice.
- `render_diagnostic_ab_videos.py`: render history, constant velocity, KITTI checkpoint, and target-domain checkpoint into one A/B video.

## 数据转换

- `convert_yolo_results_to_motion_jsonl.py`: YOLO output to standardized frame JSONL.
- `prepare_motion_samples_from_yolo.py`: YOLO output to frame JSONL and motion samples.
- `convert_rgbt_results_to_motion_jsonl.py`: RGBT detector output to standardized frame JSONL.
- `prepare_motion_samples_from_rgbt.py`: RGBT output to frame JSONL and motion samples.
- `convert_kitti_tracking_labels_to_yolo_jsonl.py`: KITTI tracking labels to YOLO-style rows.
- `build_motion_prediction_dataset.py`: frame-level detections to motion samples.
- `rebuild_motion_samples_from_frames.py`: rebuild samples from existing `frames.jsonl`.
- `merge_motion_samples_jsonl.py`: merge multiple sample JSONL files.
- `split_motion_samples.py`: split sample JSONL by session into train/val/test files.
- `build_public_video_pack.py`: build a YAML-defined public-video pseudo-label pack such as `public_video_v2`, including per-clip `diagnostics.json`.
- `build_derived_motion_pack.py`: create a versioned tracker-derived pack from frozen `frames.jsonl`, with source hashes and overwrite protection.

## 训练、评估与展示

- `train_motion_predictor.py`: train or finetune from YAML config.
- `eval_motion_predictor.py`: evaluate a checkpoint with ADE/FDE and constant-velocity metrics.
- `calibrate_uncertainty_threshold.py`: estimate serving no-predict uncertainty thresholds on validation samples.
- `demo_motion_predictor.py`: run a single sample through the model.
- `predict_from_frames.py`: run the serving pipeline on standardized frame JSONL and write prediction JSONL.
- `generate_model_effect_video.py`: render one checkpoint on one raw video.
- `public_video_to_motion_finetune.py`: convert one public video to pseudo labels and optional finetune config/run.
- `build_mixkit_open_video_pack.py`: batch-build the current Mixkit public-video pack.
