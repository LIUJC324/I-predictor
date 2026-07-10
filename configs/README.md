# Configs Index

Current configs are intentionally limited to the active display and regression workflow.

## Core

- `default_motion_predictor.yaml`: minimal default training config.
- `kitti_motion_predictor.yaml`: KITTI pixel-domain training config.
- `target_domain_finetune.yaml`: current public-video target-domain finetune config.
- `target_domain_finetune_session_split.yaml`: target-domain finetune config using explicit session-level train/val/test files.
- `target_domain_finetune_public_v2_session_split.yaml`: next public-video v2 session split finetune config.

## Diagnostics And Regression

- `diagnostic_set.yaml`: fixed public-video diagnostic clips, filters, checkpoints, and output paths.
- `baseline_comparison.yaml`: fixed model-vs-constant-velocity comparison runs.
- `public_video_v2.yaml`: configured Mixkit public-video v2 pack with source pages, usage roles, and scene tags.
- `public_video_v2_bytetrack.yaml`: derived-data recipe that rebuilds samples from frozen v2 frames with class-aware ByteTrack.
- `target_domain_finetune_public_v2_bytetrack_session_split.yaml`: short finetune config for the versioned ByteTrack split.
- `baseline_comparison_public_v2_bytetrack.yaml`: KITTI, historical target-domain, and ByteTrack-finetuned checkpoint comparison.
- `serving_regression_public_v2_bytetrack.yaml`: fixed crowded, low-light, and daylight serving gates with calibrated uncertainty and minimum FPS.
- `stream_stability_public_v2_bytetrack.yaml`: repeated-session RSS, GPU-memory, throughput, reset, and active-track stability gates.
- `baseline_comparison_public_v2.yaml`: comparison template for public-video v2 validation.
- `regression/kitti_eval_run_20260416_173002.yaml`: KITTI checkpoint regression eval config.

Use `scripts/run_tracker_ab.py --config configs/diagnostic_set.yaml` for tracker A/B. Keep `simple_iou` as the historical baseline; the class-aware `byte_track` backend passed the public-v2 fixed gate and should be used through a new versioned data recipe rather than by overwriting old pack metadata.

## Examples

- `yolo_field_mapping.example.json`: example field mapping for arbitrary YOLO JSON/JSONL outputs.

Historical AV2, MOT17, and multi-run KITTI ablation configs were removed to keep the repository focused on the current Dachuang demo workflow.
