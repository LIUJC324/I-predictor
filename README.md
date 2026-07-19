# i-predictor

`i-predictor` 是一个面向智驾场景的人车轨迹预测项目。它不替代上游检测器，而是在连续检测结果之上完成目标跟踪、历史轨迹建模、未来轨迹预测、质量诊断和统一结果导出，帮助回答“行人或车辆接下来可能往哪里移动”。

当前主线采用像素平面轨迹预测：输入来自 YOLO、RGBT 或 KITTI 等检测结果，经过 tracking-by-detection 获得稳定 `track_id` 和历史状态，再由 `TransformerFusionPredictor` 输出未来轨迹、速度、融合权重和不确定度。没有相机标定时，输出只解释为图像像素坐标；需要地面坐标时可通过 homography 接口显式转换。

## 当前状态

项目已经具备完整研究原型闭环。交付边界是“可安装、可复现、可审计、可接入、可展示/答辩”，明确不包含生产级智驾部署或安全认证。

- 标准数据结构：`FrameDetections`、`TrackObservation`、`MotionPredictionSample`、`TrajectoryPrediction`。
- 跟踪模块：保留 `simple_iou` baseline，并提供 `sort_like` 与按类别隔离的 `byte_track` 后端；ByteTrack 已通过 public-v2 固定鲁棒性门禁。
- 预测模型：`TransformerFusionPredictor` 提供历史状态、空间 patch、质量特征和误差反馈分支；历史正式 checkpoint 使用显式 `legacy_zero_context_v1`，每条输出都会披露空间 patch 与 recent error 是不可用的零输入。
- 评估链路：ADE、FDE、velocity L1、point RMSE，以及常速度 baseline。
- 服务接口：`src/serving/` 支持单流 pipeline 和共享单模型的多摄像头服务，可从标准化检测帧输出统一预测结果。
- 模型发布：`configs/checkpoint_registry.yaml` 统一记录 checkpoint 版本、SHA-256、数据/模型契约、适配 tracker、不确定度阈值和显式 fallback。
- idsafe-v2 研究闭环：新数据、训练候选和 val-only 选择证据已封存；候选未通过总体、拥挤/混合交通和 80% 保留集 FDE 门禁，因此没有注册为 serving profile，也没有读取 final test。
- 发布工程：提供 wheel/CLI、Python 3.11 环境锁、20 项资产清单、上游队列样例、版本化 homography 接口样例、自包含答辩面板和内容寻址发布 manifest。

当前固定结果保留在 `outputs/diagnostics/baseline_comparison.md`。已有 target-domain checkpoint 在同域伪标签验证上明显优于常速度 baseline，但公开视频伪标签不能等同人工真值，也不能作为安全指标。

## 环境安装

正式发布环境使用 Python 3.11。Windows 多 Python 环境下优先使用 `py -3.11`：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -c constraints/research_prototype_py311.txt -e .
i-predictor-preflight --constraints constraints/research_prototype_py311.txt
```

PyTorch 的 CUDA 版本与本机驱动有关；如果默认安装不匹配，请按 PyTorch 官方安装页选择对应命令。

外部 checkpoint、数据与证据恢复后执行：

```powershell
i-predictor-assets --manifest release/asset_manifest.yaml --scope strict
```

完整安装、资产恢复和 wheel 说明见 `docs/INSTALLATION.md`。

## 发布与展示入口

- `release/release_profile.yaml`：默认 profile、版本、边界和 warning。
- `release/asset_manifest.yaml`：ignored/local 资产的 SHA-256、size、许可/恢复策略。
- `docs/RELEASE.md`：从干净 revision 构建源码归档、wheel、证据与 terminal manifest。
- `docs/INTEGRATION.md`：标准帧、队列生命周期、重试/no-predict 与坐标契约。
- `docs/DEMO_AND_DEFENSE.md`：自包含 HTML 面板和 8 分钟答辩叙事。

## 仓库结构

```text
configs/   训练、评估、诊断和 tracker A/B 配置
constraints/ Python 3.11 正式直接依赖锁
docs/      状态、需求、测试、checkpoint 和流水线说明
examples/  上游队列接入参考样例
release/   发布 profile 与外部资产清单
scripts/   数据转换、训练、评估、健康检查和预测入口
src/       可复用 Python 包代码
outputs/   本地生成产物，默认不提交
datasets/  本地数据集和伪标签包，默认不提交
```

核心模块：

- `src/data/structures.py`：统一输入、样本和预测输出 schema。
- `src/tracking/tracker.py`、`src/tracking/byte_track.py`：`simple_iou`、`sort_like` 与 ByteTrack tracking backend。
- `src/prediction/`：数据集、指标和模型代码。
- `src/prediction/checkpoint_registry.py`：版本化 checkpoint 校验与运行时 profile 解析。
- `src/serving/`：共享模型运行时、单/多流有状态推理、资源隔离和坐标转换工具。

## 主流程

推荐运行路径：

```text
原始视频 / 检测 JSON / KITTI 标签
        -> FrameDetections JSONL
        -> tracker
        -> MotionPredictionSample JSONL
        -> train/eval
        -> TrajectoryPrediction JSONL
```

无外部数据的基础健康检查：

```powershell
python scripts/health_check.py --profile core
```

本机已有 checkpoint 和诊断产物时运行完整回归：

```powershell
python scripts/health_check.py --profile full --device auto
```

正式验收使用严格模式；它会要求 checkpoint 注册表、版本化 ByteTrack 数据、候选权重、三场景 serving、单流持续运行和三流并发资产全部存在：

```powershell
python scripts/health_check.py --profile full --strict --device auto
python scripts/audit_checkpoint_registry.py --registry configs/checkpoint_registry.yaml
python scripts/run_serving_regression_suite.py --config configs/serving_regression_public_v2_bytetrack.yaml
python scripts/run_multistream_stability_test.py --config configs/multistream_stability_public_v2_bytetrack.yaml
```

如果本机 `python` 不是带有 PyTorch 的解释器，可改用：

```powershell
py -3.11 scripts/health_check.py --profile full --device auto
```

生成验收就绪汇总报告：

```powershell
py -3.11 scripts/generate_acceptance_report.py
```

输出：
- `outputs/diagnostics/acceptance_report.json`
- `outputs/diagnostics/acceptance_report.md`

导出小规模人工核验清单：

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

人工回填 `manual_review_cases.csv` 后汇总结果：

```powershell
python scripts/summarize_manual_review_results.py `
  --review-csv outputs/diagnostics/manual_review_cases.csv
```

输出：
- `outputs/diagnostics/manual_review_summary.json`
- `outputs/diagnostics/manual_review_summary.md`

`manual_label` 只能使用：`correct`、`acceptable`、`minor_drift`、`wrong_direction`、`large_drift`、`false_positive_track`、`bad_no_predict`、`unsafe_prediction`、`unclear`。非法标签会让汇总状态变为 `invalid_labels`，不能作为验收证据。

从 YOLO 输出构建 motion samples：

```powershell
python scripts/prepare_motion_samples_from_yolo.py `
  --input path\to\yolo.jsonl `
  --frames-output outputs\example\frames.jsonl `
  --samples-output outputs\example\motion_samples.jsonl `
  --tracker-type simple_iou
```

正式训练前按 session 划分数据：

```powershell
python scripts/split_motion_samples.py `
  --input datasets\motion_samples\open_mixkit_pack\merged_motion_samples_occlproxy.jsonl `
  --output-dir datasets\motion_samples\open_mixkit_pack\splits `
  --val-ratio 0.15 `
  --test-ratio 0.15
```

已固化的目标域 session 划分配置：

- `configs/target_domain_finetune_session_split.yaml`
- 输出 manifest：`datasets/motion_samples/open_mixkit_pack/splits/motion_samples_split_manifest.json`

训练模型：

```powershell
python scripts/train_motion_predictor.py --config configs/default_motion_predictor.yaml
```

复现模型与常速度 baseline 对比：

```powershell
python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto
```

从标准化检测帧输出统一预测 JSONL：

```powershell
python scripts/predict_from_frames.py `
  --frames outputs\example\frames.jsonl `
  --checkpoint-profile bytetrack_public_v2 `
  --output outputs\example\predictions.jsonl `
  --coordinate-frame pixel
```

正式 serving 优先使用 `--checkpoint-profile`。它会校验权重哈希、模型/数据契约、坐标系和 tracker 兼容性，并从 profile 读取 tracker 与 no-predict 阈值。`--checkpoint <best.pt>` 仅保留给历史实验和临时诊断，summary 会明确标记为未经过注册表验证。

多摄像头接入使用 `MultiStreamPredictionService`：服务只加载一份 `PredictionModelRuntime`，每个 `stream_id` 拥有独立 tracker、生命周期和锁。同一路流严格串行，不同流的跟踪前后处理可并发；某一路异常不会重置其他流。固定并发门禁命令：

```powershell
python scripts/run_multistream_stability_test.py `
  --config configs/multistream_stability_public_v2_bytetrack.yaml `
  --device auto
```

固定诊断集上的 tracker A/B：

```powershell
python scripts/run_tracker_ab.py --config configs/diagnostic_set.yaml
```

输出：

- `outputs/diagnostics/tracker_ab/tracker_ab.json`
- `outputs/diagnostics/tracker_ab/tracker_ab.md`

当前结论：`sort_like` 未通过固定门禁；实例级 ID 隔离的 `byte_track` 在 public-v2 四段固定视频上通过门禁，拥挤横穿 `history_too_short` 相对下降约 `56.54%`，总样本增加约 `6.03%`，velocity jump 下降约 `56.25%`，ID switch proxy 下降约 `51.20%`。`simple_iou` 继续作为历史 baseline，下一版伪标签数据优先采用 ByteTrack。

上述结论来自冻结 frames 上重新运行 tracker 的诊断 proxy，不代表现有 `public_video_v2_bytetrack` 数据包和 `run_20260710_201437` 已满足实例级 ID 契约；二者生成于该修复之前，后续必须发布新的 idsafe 数据与 checkpoint 版本。

不确定度阈值校准：

```powershell
python scripts/calibrate_uncertainty_threshold.py `
  --config configs/target_domain_finetune.yaml `
  --checkpoint outputs/train_runs/run_20260624_010107/best.pt `
  --device auto
```

当前 `public_video_v2` 验证集推荐 `max_mean_uncertainty≈43.22`，保留率约 `75%`；被拒绝样本的 FDE 更高，适合作为 serving no-predict 策略的初始阈值。

无自采条件下的下一版公开视频包：

```powershell
python scripts/build_public_video_pack.py `
  --config configs/public_video_v2.yaml `
  --device cpu `
  --max-frames 450

python scripts/split_motion_samples.py `
  --input datasets\motion_samples\public_video_v2\merged_motion_samples.jsonl `
  --output-dir datasets\motion_samples\public_video_v2\splits `
  --pack-config configs\public_video_v2.yaml
```

`public_video_v2` 固定 10 段 Mixkit 公开视频，其中 9 段进入 train/val/test，1 段作为 `qualitative_only` 保留。每段都显式记录 `source_page`、license、`scene_tags` 和 `usage`；该包仍是 YOLO 伪标签，不视为人工真值。
构建后每段 clip 会写出 `diagnostics.json`，记录样本数、类别分布、track 数、短轨迹比例、最大 bbox 占比和速度跳变。

从冻结的 v2 frames 构建独立 ByteTrack 数据版本，不重跑 YOLO：

```powershell
python scripts/build_derived_motion_pack.py --config configs/public_video_v2_bytetrack.yaml
python scripts/split_motion_samples.py `
  --input datasets\motion_samples\public_video_v2_bytetrack\merged_motion_samples.jsonl `
  --output-dir datasets\motion_samples\public_video_v2_bytetrack\splits `
  --pack-config configs\public_video_v2.yaml
python scripts/train_motion_predictor.py --config configs/target_domain_finetune_public_v2_bytetrack_session_split.yaml
```

派生 manifest 会记录源配置及 frames 的 SHA-256、tracker 参数、逐 clip 诊断和样本数；脚本拒绝在源目录内原地重建。当前历史数据版包含 train `10649`、val `975`、test `2038` 条样本，但尚未记录 `backend_version` 或 `byte_track_instance_scoped_ids`，不能作为 idsafe 版本。

## Tracker 与输出语义

`tracker_type` 支持：

- `simple_iou`：可复现 baseline，使用贪心 IoU 关联。
- `sort_like`：无额外依赖的 SORT 风格 tracker，使用常速度预测框、中心距离门控和低置信二阶段匹配。
- `byte_track`：基于 Ultralytics ByteTrack，按目标类别独立关联并映射为项目级唯一 ID，支持 Kalman 预测、遮挡恢复和置信度融合。

预测输出包含：

- `coordinate_frame`：`pixel`、`agent_centric` 或 `ground_plane`。
- `prediction_status`：`ok`、`history_too_short`、`track_too_young`、`large_bbox`、`velocity_jump` 或 `high_uncertainty`。
- `quality_diagnostics`：置信度、track age、miss streak、bbox 面积比例、速度跳变、拥挤重叠 proxy。
- prediction summary：总 track 数、`prediction_status_counts`、`ok_ratio` 和 `no_predict_ratio`。
- `runtime_stats`：接收/处理/拒绝帧数、处理失败、session/order reset、累计预测数和最大活跃轨迹。

下游系统应根据 `prediction_status` 判断是否使用预测结果，而不是盲目信任每条轨迹。

每个实时摄像头或有序流应创建一个 `MotionPredictionPipeline` 实例。`session_id` 变化默认自动清空 tracker；重复或倒退的 frame index/timestamp 默认抛出 `FrameOrderError`，避免产生异常速度。可用 `frame_order_policy=reset` 支持摄像头计数器重启；处理异常后 pipeline 会清空不确定状态并允许安全重试。
同一校验也用于 motion sample 构建，非法检测或非单调时间序列不会被静默写入训练伪标签。

## 文档入口

建议阅读顺序：

1. `AGENTS.md`：贡献规范和仓库约定。
2. `docs/STATUS.md`：当前进度和已知短板。
3. `docs/REQUIREMENTS.md`：项目目标和边界。
4. `docs/TESTING.md`：健康检查、smoke、audit 和回归命令。
5. `docs/DIAGNOSTIC_EVALUATION.md`：固定诊断集和 tracker A/B 规则。
6. `docs/CHECKPOINT_MATRIX.md`：checkpoint 数据域和安全使用规则。
7. `docs/PUBLIC_VIDEO_PIPELINE.md`：公开视频伪标签流程。
8. `docs/PLANNING.md`：后续阶段路线。

## 当前局限

- 公开视频伪标签适合回归和相对对比，不适合作为安全认证指标。
- 像素轨迹依赖相机视角；没有标定时不能解释为米制驾驶轨迹。
- 当前模型只有轻量目标级上下文，更强多目标交互仍是后续工作。
- 上游检测器质量仍然显著影响最终预测鲁棒性。
- 当前三流服务采用共享模型锁保护的保守实现，尚未做跨流 batch inference；更高并发吞吐仍需批处理和更长压力测试。

## 近期工程结论

- `simple_iou` 新增默认关闭的中心距离 fallback 参数：`center_fallback_distance`、`center_fallback_min_iou`、`center_fallback_max_speed`、`center_fallback_max_scale_ratio` 和 `center_fallback_min_velocity_cosine`，用于拥挤场景实验，不改变历史默认行为。
- 2026-06-25 的 public-v2 lifecycle 调参显示，center fallback 能降低拥挤横穿场景的 `history_too_short`，但会显著放大 `velocity_jump_count`，因此暂不写入 `configs/public_video_v2.yaml` 默认配置。
- 加入速度和尺度门控后，`simple_iou_center_120_gated_strict` 能把 velocity jump 恶化压到 `0%`，但 ID switch proxy 仍恶化约 `25.43%`，仍不满足固定验收规则。
- 加入运动方向一致性后，`simple_iou_center_120_motion_consistent` 的 ID switch proxy 恶化降至约 `16.49%`，但拥挤横穿 `history_too_short` 只下降约 `3.23%`，仍不满足固定验收规则。
- 2026-07-11 修复 Ultralytics 跨实例全局 ID 重置后，ByteTrack 复验仍通过固定规则：拥挤 `history_too_short` 下降约 `56.54%`，总样本增加约 `6.03%`，velocity jump 下降约 `56.25%`，ID switch proxy 下降约 `51.20%`。
- `simple_iou` 继续保留为历史可复现 baseline；独立 `public_video_v2_bytetrack` 数据版已从冻结 frames 构建，共 `13662` 条样本，未覆盖历史包。该包和对应 checkpoint 早于实例级 ID 修复，不得称为 idsafe。
- 6 epoch 短轮微调产出 `run_20260710_201437`：ByteTrack val FDE `23.03`（常速度 `69.91`），test FDE 从微调前 `12.99` 降至 `12.45`；夜间 val 切片小幅退化，暂保留旧 checkpoint 作为回退。
- 新 checkpoint 的不确定度建议阈值为 `51.1550`，val 保留率约 `84.92%`；拥挤、低光和白天 serving 回归的 `ok_ratio` 分别约为 `50.98%`、`88.39%` 和 `66.63%`。
- checkpoint 注册表审计已覆盖 3 个 profile；当前稳定、ByteTrack 和 KITTI profile 均通过 SHA-256 与契约校验。正式 ByteTrack 门禁要求选中 `public_v2_bytetrack_20260710` 且禁止静默 fallback。
- 流式稳定性门禁连续处理 5 个 session、2250 帧：拒绝/失败为 `0`，自动 reset `4` 次；2026-07-13 本机单次复验为 `207.66 FPS`，RSS/GPU 峰值增长约 `4.10/0.92 MB`，最大活跃轨迹 `10`。该快照用于回归审计，不是容量承诺。
- 三流并发门禁处理 `1956/1956` 帧；2026-07-13 本机单次独占复验为 `174.13 FPS`，RSS/GPU 峰值增长约 `7.05/1.45 MB`；固定注入 `1` 次 frame-order 故障，隔离和恢复均为 `1` 次、非预期错误为 `0`，模型只加载 `1` 次且逐流两轮签名一致，最终快照为 `quiescent`。该快照同样不代表生产容量或安全结论。
- serving 输出的 `quality_diagnostics` 已包含 `association_score`、`association_center_fallback`、`association_center_speed`、`association_scale_ratio` 和 `association_velocity_cosine`，可用于判断轨迹是否由 fallback 续接以及续接是否可信。
- `export_manual_review_cases.py` 可从预测 JSONL 中按风险和场景多样性抽取人工核验样本，缓解公开视频伪标签缺少人工真值的问题；当前本地清单为 60 个样本。
- `render_manual_review_sheet.py` 可把核验样本渲染成自包含 HTML，小图中蓝色为历史轨迹、红色为预测轨迹，并提供可选 source video 时间点链接，便于人工判断。
- `summarize_manual_review_results.py` 可汇总组员回填后的 `manual_label`、`review_status` 和 `review_notes`，输出 reviewed ratio、标签分布、非法标签数和 critical error 比例；当前本地结果仍是 `pending`，因为 60 个样本尚未人工回填。
