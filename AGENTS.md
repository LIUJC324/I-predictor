# Repository Guidelines

## Project Structure & Module Organization

This repository is a Python motion-prediction project. Core reusable code lives in `src/`: `src/data/` defines frame, detection, and trajectory structures; `src/tracking/` contains tracking-by-detection logic; `src/prediction/` contains datasets, metrics, and model code, including `models/transformer_fusion_predictor.py`; `src/serving/` is reserved for serving interfaces. Operational scripts live in `scripts/`, training and evaluation YAML files in `configs/`, project notes in `docs/`, generated artifacts in `outputs/`, and local datasets in `datasets/`.

## Build, Test, and Development Commands

Run commands from the repository root.

```bash
python scripts/smoke_test_pipeline.py
python scripts/train_motion_predictor.py --config configs/default_motion_predictor.yaml
python scripts/eval_motion_predictor.py --config configs/regression/kitti_eval_run_20260416_173002.yaml
tensorboard --logdir outputs/train_runs
```

`smoke_test_pipeline.py` validates the end-to-end frame-to-sample pipeline and writes under `outputs/smoke_tests/`. The training command starts the default Transformer fusion baseline. Evaluation configs under `configs/regression/` capture known regression runs. TensorBoard is useful when a run enables logging.

## Coding Style & Naming Conventions

Use Python 3 with 4-space indentation, type hints, and small, focused modules. Follow existing patterns: `snake_case` for functions, variables, scripts, and YAML keys; `PascalCase` for classes; dataclasses with `slots=True` for structured payloads. Prefer explicit conversions and validation at data boundaries, as in `src/data/structures.py`. Keep script names action-oriented, for example `prepare_motion_samples_from_yolo.py` or `train_motion_predictor.py`.

## Testing Guidelines

There is no dedicated `pytest` suite or coverage gate yet. Use the smoke pipeline before and after changes that touch data conversion, tracking, datasets, or model forward paths. For model changes, add or run a small evaluation config and record outputs under `outputs/`, not in source directories. If adding unit tests, place them under `tests/` and name files `test_*.py`.

## Commit & Pull Request Guidelines

Recent history uses short conventional-style prefixes such as `feat:` and `chore:`. Keep commits scoped and imperative, for example `feat: add kitti regression config`. Pull requests should describe the changed pipeline stage, list commands run, mention affected configs or datasets, and include metrics, logs, or screenshots for training/evaluation changes.

## Security & Configuration Tips

Do not commit generated outputs, private datasets, credentials, or large model artifacts unless they are intentional project assets. Treat `datasets/` and `outputs/` as local working areas. Keep reusable defaults in `configs/`, and document any new required input schema in `docs/`.
