# Configs Index

Current configs are intentionally limited to the active display and regression workflow.

## Core

- `default_motion_predictor.yaml`: minimal default training config.
- `kitti_motion_predictor.yaml`: KITTI pixel-domain training config.
- `target_domain_finetune.yaml`: current public-video target-domain finetune config.

## Diagnostics And Regression

- `diagnostic_set.yaml`: fixed public-video diagnostic clips, filters, checkpoints, and output paths.
- `baseline_comparison.yaml`: fixed model-vs-constant-velocity comparison runs.
- `regression/kitti_eval_run_20260416_173002.yaml`: KITTI checkpoint regression eval config.

`diagnostic_set.yaml` is also the main place to A/B tracking settings. Keep
`tracker_type: simple_iou` for the reproducible baseline, or switch one run to
`sort_like` when testing the prediction-aided tracker.

## Examples

- `yolo_field_mapping.example.json`: example field mapping for arbitrary YOLO JSON/JSONL outputs.

Historical AV2, MOT17, and multi-run KITTI ablation configs were removed to keep the repository focused on the current Dachuang demo workflow.
