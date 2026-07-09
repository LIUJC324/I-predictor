# 仓库协作指南

## 项目结构与模块组织

本仓库是面向智驾场景的人车轨迹预测项目。核心可复用代码位于 `src/`：`src/data/` 定义检测帧、轨迹观测、样本和预测输出结构；`src/tracking/` 提供 `simple_iou` 与 `sort_like` tracker；`src/prediction/` 包含数据集、指标和 `TransformerFusionPredictor`；`src/serving/` 封装离线/在线推理管线与坐标转换。运行脚本位于 `scripts/`，配置位于 `configs/`，说明文档位于 `docs/`。`outputs/` 和 `datasets/` 是本地工作目录，默认不提交。

## 构建、测试与开发命令

从仓库根目录执行命令：

```powershell
python scripts/health_check.py --profile core
python scripts/health_check.py --profile full --device auto
python scripts/train_motion_predictor.py --config configs/default_motion_predictor.yaml
python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto
python scripts/predict_from_frames.py --frames outputs/smoke_tests/latest_frames.jsonl --checkpoint outputs/train_runs/run_20260624_010107/best.pt --output outputs/smoke_tests/predictions.jsonl
```

`core` 健康检查覆盖编译和 smoke 链路；`full` 会额外运行 artifact audit 与 baseline comparison。训练、评估和预测命令都应优先使用 `configs/` 中可追溯的配置。

## 代码风格与命名约定

使用 Python 3、4 空格缩进、类型标注和小型聚焦模块。函数、变量、脚本名和 YAML 键使用 `snake_case`，类名使用 `PascalCase`。结构化载荷优先使用 `@dataclass(slots=True)`。数据边界要显式校验和转换，参考 `src/data/structures.py`。新增脚本命名应描述动作，例如 `split_motion_samples.py`、`predict_from_frames.py`。

## 测试与评估规范

修改数据转换、tracker、dataset、模型 forward 或 serving 接口后，至少运行 `python scripts/health_check.py --profile core`。涉及 checkpoint、诊断集或指标结论时，运行 `python scripts/health_check.py --profile full --device auto`。正式训练前优先使用 `scripts/split_motion_samples.py` 做 session 级 train/val/test 划分，避免轨迹泄漏。所有新实验结果写入 `outputs/`，不要写入源码目录。

涉及 tracker 鲁棒性时运行 `python scripts/run_tracker_ab.py --config configs/diagnostic_set.yaml`，只比较 tracker 变量，不重跑 YOLO。涉及 no-predict 策略时运行 `python scripts/calibrate_uncertainty_threshold.py --config configs/target_domain_finetune.yaml --checkpoint outputs/train_runs/run_20260624_010107/best.pt --device auto`，并把推荐阈值写入实验记录。需要补人工可信度证据时，先运行 `python scripts/export_manual_review_cases.py --predictions <predictions.jsonl> --limit 60` 导出核验清单，再运行 `python scripts/render_manual_review_sheet.py --cases-json outputs/diagnostics/manual_review_cases.json` 生成 HTML 辅助查看；人工回填后运行 `python scripts/summarize_manual_review_results.py --review-csv outputs/diagnostics/manual_review_cases.csv` 汇总结果。`manual_label` 必须使用脚本输出的允许标签，否则汇总状态会变成 `invalid_labels`；产物仍保存在 `outputs/`。

新增 tracker 策略时必须保持默认行为兼容。`simple_iou` 的 `center_fallback_distance`、`center_fallback_min_iou`、`center_fallback_max_speed`、`center_fallback_max_scale_ratio` 和 `center_fallback_min_velocity_cosine` 默认应保持禁用；只有 `scripts/tune_tracker_lifecycle.py` 的固定规则通过后，才允许更新 `configs/public_video_v2.yaml` 中的默认 tracker 参数。

涉及公开视频数据扩展时，优先修改 `configs/public_video_v2.yaml`，每段视频必须包含 `source_page`、`download_url`、`usage` 和 `scene_tags`。构建前先运行 `python scripts/build_public_video_pack.py --config configs/public_video_v2.yaml --dry-run`，确认命令和 license 记录无误。

## 提交与拉取请求规范

提交信息使用简短中文祈使句或 conventional 前缀，例如 `feat: 增加统一推理接口`、`docs: 更新项目运行说明`。每次提交保持范围清晰：说明改动的流水线阶段、涉及配置、运行过的检查命令和关键指标变化。PR 应包含问题背景、主要改动、验证命令、受影响数据/配置，以及必要的输出路径或截图。

## 安全与配置提示

不要提交私有数据集、生成视频、训练输出、凭据或大模型权重，除非它们是明确需要版本管理的项目资产。`datasets/`、`outputs/`、`weights/`、`checkpoints/` 视为本地工作区。新增坐标系、输入格式或输出 schema 时，必须同步更新 README 或 `docs/` 中的说明。
