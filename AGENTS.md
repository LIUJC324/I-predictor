# 仓库协作指南

## 项目结构与模块组织

本仓库是面向智驾场景的人车轨迹预测项目。核心可复用代码位于 `src/`：`src/data/` 定义数据结构；`src/tracking/` 提供 `simple_iou`、`sort_like` 与类别隔离 `byte_track`；`src/prediction/` 包含数据集、指标和 `TransformerFusionPredictor`；`src/serving/` 封装推理与坐标转换。脚本、配置和文档分别位于 `scripts/`、`configs/`、`docs/`；`outputs/` 与 `datasets/` 默认不提交。

## 构建、测试与开发命令

从仓库根目录执行命令：

```powershell
python scripts/health_check.py --profile core
python scripts/health_check.py --profile full --device auto
python scripts/train_motion_predictor.py --config configs/default_motion_predictor.yaml
python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto
python scripts/predict_from_frames.py --frames outputs/smoke_tests/latest_frames.jsonl --checkpoint-profile bytetrack_public_v2 --output outputs/smoke_tests/predictions.jsonl
```

`core` 健康检查覆盖编译、单测和 smoke 链路；`full` 还会运行 checkpoint 注册表审计、artifact audit、baseline comparison、三场景 serving、单流持续运行和三流并发门禁。训练、评估和预测命令都应优先使用 `configs/` 中可追溯的配置。

## 代码风格与命名约定

使用 Python 3、4 空格缩进、类型标注和小型聚焦模块。函数、变量、脚本名和 YAML 键使用 `snake_case`，类名使用 `PascalCase`。结构化载荷优先使用 `@dataclass(slots=True)`。数据边界要显式校验和转换，参考 `src/data/structures.py`。新增脚本命名应描述动作，例如 `split_motion_samples.py`、`predict_from_frames.py`。

## 测试与评估规范

修改数据转换、tracker、dataset、模型 forward 或 serving 接口后，至少运行 `python scripts/health_check.py --profile core`。涉及 checkpoint、诊断集或指标结论时，运行 `python scripts/health_check.py --profile full --device auto`。正式训练前优先使用 `scripts/split_motion_samples.py` 做 session 级 train/val/test 划分，避免轨迹泄漏。所有新实验结果写入 `outputs/`，不要写入源码目录。

正式验收运行 `python scripts/health_check.py --profile full --strict --device auto`。严格模式要求 checkpoint 注册表、ByteTrack 数据版本、候选权重、三场景 serving、单流与多流稳定性资产全部可用；普通 `full` 允许缺失本地大资产时标记 skipped。

正式 serving 使用 `--checkpoint-profile`，不要在发布配置中重复写 checkpoint 路径、tracker 和不确定度阈值。新增或替换权重时更新 `configs/checkpoint_registry.yaml` 的 SHA-256、模型/数据契约和生命周期，并运行 `scripts/audit_checkpoint_registry.py`；正式门禁必须写明 `expected_checkpoint_id` 与是否允许 fallback。

修改 serving 状态管理时必须运行 `tests/test_serving_runtime.py`、`tests/test_serving_pipeline_lifecycle.py` 和 `run_stream_stability_test.py`。不要绕过 session/order 契约：每路有序流使用独立 pipeline，跨 session 默认 reset，乱序默认报错，异常处理后必须回到可重试的干净状态。

修改共享模型或多流管理时必须运行 `tests/test_multistream_serving.py` 和 `run_multistream_stability_test.py`。每路 tracker/lifecycle 必须隔离，正式服务只加载一份模型；同流更新串行、首帧失败不能泄漏容量，跨流故障不得互相重置。

涉及 tracker 鲁棒性时运行 `python scripts/run_tracker_ab.py --config configs/diagnostic_set.yaml`，只比较 tracker 变量，不重跑 YOLO；正式选择使用 `tune_tracker_lifecycle.py` 的固定规则。涉及 no-predict 时运行 `calibrate_uncertainty_threshold.py`。人工可信度证据通过 `export_manual_review_cases.py`、`render_manual_review_sheet.py` 和 `summarize_manual_review_results.py` 闭环；`manual_label` 必须使用允许标签，产物保存在 `outputs/`。

新增 tracker 必须保持历史 baseline 可复现。`simple_iou` 的 center fallback 默认禁用；ByteTrack 依赖 `lap>=0.5.12`，必须按类别独立跟踪并使用实例级内部 ID，避免人车 ID 互换和多流全局计数污染。只有固定门禁通过后才能用于新数据版本；不要原地覆盖已经发布的数据包配置和指标。

从冻结 frames 派生 tracker 数据版本时使用 `build_derived_motion_pack.py`；recipe 必须单独指定源/目标根目录，manifest 要保留源配置和 frames 哈希。划分仍使用源 pack 的 `usage`，避免 session 泄漏。

涉及公开视频数据扩展时，优先修改 `configs/public_video_v2.yaml`，每段视频必须包含 `source_page`、`download_url`、`usage` 和 `scene_tags`。构建前先运行 `python scripts/build_public_video_pack.py --config configs/public_video_v2.yaml --dry-run`，确认命令和 license 记录无误。

## 提交与拉取请求规范

提交信息使用简短中文祈使句或 conventional 前缀，例如 `feat: 增加统一推理接口`、`docs: 更新项目运行说明`。每次提交保持范围清晰：说明改动的流水线阶段、涉及配置、运行过的检查命令和关键指标变化。PR 应包含问题背景、主要改动、验证命令、受影响数据/配置，以及必要的输出路径或截图。

## 安全与配置提示

不要提交私有数据集、生成视频、训练输出、凭据或大模型权重，除非它们是明确需要版本管理的项目资产。`datasets/`、`outputs/`、`weights/`、`checkpoints/` 视为本地工作区。新增坐标系、输入格式或输出 schema 时，必须同步更新 README 或 `docs/` 中的说明。
