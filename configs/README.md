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
- `baseline_comparison_public_v2.yaml`: comparison template for public-video v2 validation.
- `regression/kitti_eval_run_20260416_173002.yaml`: KITTI checkpoint regression eval config.

Use `scripts/run_tracker_ab.py --config configs/diagnostic_set.yaml` for tracker A/B. Keep `tracker_type: simple_iou` as the reproducible default unless the fixed diagnostic set shows stable gains across day, night, and crowded clips.

## Examples

- `yolo_field_mapping.example.json`: example field mapping for arbitrary YOLO JSON/JSONL outputs.

Historical AV2, MOT17, and multi-run KITTI ablation configs were removed to keep the repository focused on the current Dachuang demo workflow.
