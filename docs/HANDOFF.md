# 项目交接说明

更新时间：2026-07-13

## 一句话结论

`i-predictor` 当前定位是可运行、可复现、可继续验收的智驾轨迹预测研究原型，不是生产级或安全认证系统。共享模型多流 serving、关闭/故障恢复语义、真实故障注入、逐流签名、静默快照和 fail-closed 验收已经完成 M1 加固；当前最重要的未闭环项是 ByteTrack 实例级 ID 修复后的独立数据/权重版本、人工可信度 `0/60`、真实地面坐标标定、上游接入和可安装资产交付。

## 当前 Git 状态

- 分支：`codex/research-prototype-release`。
- 当前 HEAD：`d83ce5d test: 收紧多流验收证据`。
- M1 主线提交已包含共享模型运行时、多流服务状态机、逐流故障隔离、静默快照、稳定性门禁和验收收紧。
- 2026-07-13 用户要求中断；所有并行 agent 已停止，当前没有 Python 或长门禁进程。
- `datasets/`、`outputs/`、`*.pt` 是本地实验资产，受 `.gitignore` 管理，不应直接提交。
- 不要用 `git reset --hard`、`git checkout -- .` 或其他破坏性命令覆盖当前工作树。

## 中断时工作树清单

以下内容均未提交，恢复时必须逐组审查和验证，不能一次性全部 stage：

### A. M1 Task6 集成候选

- ByteTrack 实例级内部 ID：`src/tracking/byte_track.py`、`tests/test_byte_track.py`。
- health/registry 接入：`scripts/health_check.py`、`tests/test_health_check.py`、`tests/test_checkpoint_registry.py`。
- serving 质量值门禁：`scripts/run_serving_regression_suite.py`、`tests/test_serving_regression_suite.py`、`configs/serving_regression_public_v2_bytetrack.yaml`。
- 匹配文档：`AGENTS.md`、`README.md`、`configs/README.md`、`docs/PLANNING.md`、`docs/README.md`、`docs/REQUIREMENTS.md`、`scripts/README.md`。

这些改动在 batch 优化开始前通过了 49 项定向测试。新增 ByteTrack API 契约覆盖 `activate=1`、`re_activate(new_id=True)=2`、内部 reset 后重新从 1 开始，以及多 class/manager allocator 不互相重置。serving gate 新增 `required_quality_values`，要求 `tracker_is_byte_track=1.0` 和 `byte_track_instance_scoped_ids=1.0`，缺失、零值和非法类型均失败。

### B. 帧内 batch 推理半成品

- 计划：`docs/superpowers/plans/2026-07-13-frame-batched-serving.md`。
- 实现：`src/serving/pipeline.py`。
- 新测试：`tests/test_serving_batch_inference.py`。

首轮 RED 已完成：3 项最小测试中，3 条 ok 轨迹实际 forward 3 次、混合场景 2 次，均未满足“一帧一次 batch”；全 no-predict 零 forward 已通过。随后 `pipeline.py` 已改为收集同帧 histories、批量 forward 和按 index 回填，但用户中断发生在 GREEN 运行之前。因此当前 batch 实现是**未验证半成品**，不得声称通过，也不得直接跑正式性能门禁后提交。

### C. M2 idsafe 计划草案

- `docs/superpowers/plans/2026-07-13-idsafe-data-checkpoint-closure.md`。

该计划已接受两轮严格评审并补入训练 input provenance、独立评估/选择器、registry/data hash 真校验、新 idsafe profile、同一 run evidence manifest 等内容；用户中断发生在最新一轮修改后的最终复审之前，当前仍是待复审草案，不是已批准实施计划。

### D. 本交接文档

- `docs/HANDOFF.md` 为本次中断检查点，建议单独提交，不与上述代码半成品混合。

## 架构与主流程

```text
视频/检测结果
  -> FrameDetections JSONL
  -> simple_iou / sort_like / byte_track
  -> MotionPredictionSample JSONL
  -> TransformerFusionPredictor 训练与评估
  -> MotionPredictionPipeline / MultiStreamPredictionService
  -> TrajectoryPrediction JSONL + no-predict + 质量诊断
```

- `src/data/`：检测帧、轨迹、训练样本和预测输出 schema。
- `src/tracking/`：三种 tracker、轨迹生命周期与质量特征。
- `src/prediction/`：dataset、ADE/FDE 等指标、模型和 checkpoint 注册表。
- `src/serving/`：坐标转换、单流生命周期、共享模型运行时和多流管理。
- `scripts/`：数据构建、训练、评估、诊断、回归和验收入口。
- `configs/`：正式配置与版本化 checkpoint profile。

## 已提交的 M1 事实

1. `PredictionModelRuntime` 只加载一份模型，提供真实 `runtime_instance_id`、`model_load_count`、forward 次数和失败次数。
2. `MultiStreamPredictionService` 为每路流隔离 tracker/lifecycle，保证同流 FIFO；`close()` 会阻止新请求并排空已接纳操作，容量回收和移除都会 reset pipeline。
3. 非输入类异常会先恢复到干净状态；reset 失败时流进入隔离状态，旧 pipeline 不会继续服务。首帧输入拒绝不会泄漏容量。
4. `snapshot_quiescent()` 阻止新接纳并等待在途操作结束，报告服务级与逐流 runtime 身份、活跃操作和一致性。
5. 三流门禁会向已有历史的固定流注入真实 `FrameOrderError`，验证目标流可重试、其他流 reset 数不变，并比较两轮逐流轨迹/状态/未来点/lifecycle 签名。
6. 验收报告独立复算 fault accounting、逐流签名、共享 runtime 身份和静默快照；缺字段、非法类型、禁用正式 gate 或证据不一致都会失败。

ByteTrack 实例级 ID 和 `required_quality_values` 属于上面的 Task6 未提交候选，不属于当前 HEAD；只有完成 batch 回归、full strict 和独立审查后才能写入“已提交事实”。

## 当前验证证据

最终应运行的验证命令：

```powershell
py -3.11 -m unittest discover tests
py -3.11 scripts/health_check.py --profile full --strict --device auto
py -3.11 scripts/generate_acceptance_report.py
```

截至中断时，已确认的提交态/产物证据：

- `1956/1956` 帧，聚合吞吐 `18.62 FPS`。
- 固定 frame-order 故障注入 `1` 次，隔离 `1` 次，恢复 `1` 次，非预期错误 `0` 次。
- `failed_updates=1` 与预期注入严格对应；模型加载 `1` 次，只有 `1` 个 runtime 身份。
- 最终快照为 `quiescent`；RSS 峰值增长约 `7.11 MB`，GPU 峰值增长约 `0.40 MB`。
- committed Task5 联合回归 `49/49` 通过；Task4 stability `21/21`、serving+stability 联合 `55/55` 通过。
- 在当前 batch 半成品出现前，core 健康检查通过 `3/3`，当时单测共 `142` 项；这不是当前工作树的新鲜 GREEN。
- Task6 的 ByteTrack/serving-quality/checkpoint/health 定向测试在 batch 修改前通过 `49/49`。

当前磁盘上的正式报告状态：

- multi-stream：`pass`，`18.618 FPS`，`worker_threads=3`，fault `1/1/1/1`，unexpected `0`。
- serving regression：`fail`；`sunny_crowded=5.779 FPS < 10 FPS`，其余场景通过。
- sunny 独占诊断：CPU `4.57 FPS`，CUDA `7.37 FPS`。cProfile 显示 216 帧触发约 1970 次逐轨 forward，根因是高密度帧的 batch=1 推理和 CPU 同步，不是质量值检查或偶发并行争用。
- 当前工作树尚未运行完整单测、`full --strict` 或最终 acceptance；`health_check.json` 也不是当前工作树的正式 full 证据。

后续正式 full strict 和验收报告应覆盖以下产物：

- `outputs/diagnostics/health_check.json`
- `outputs/diagnostics/acceptance_report.json`
- `outputs/diagnostics/serving_regression_public_v2_bytetrack/serving_regression_report.json`
- `outputs/diagnostics/multistream_stability_public_v2_bytetrack/multistream_stability_report.json`
- `outputs/diagnostics/manual_review_summary.json`

## 必须继续解决的问题

### P0：建立 idsafe 数据与 checkpoint

当前 `public_video_v2_bytetrack` manifest 和 `run_20260710_201437` 均早于实例级 ID 契约落地。现有自动门禁只能证明旧 candidate 可由当前 serving 加载并运行，不能证明其训练数据与当前 tracker backend 完全一致，也不能把旧权重称为 idsafe。

下一阶段应创建新版本，例如 `public_video_v2_bytetrack_idsafe_v2`，不得覆盖历史包：

1. manifest 写入 tracker backend version 和 `byte_track_instance_scoped_ids` 契约。
2. 从冻结 frames 重新派生 samples，并继续按源 pack `usage` 做 session split。
3. 比较样本数、类别分布、短轨迹、velocity jump 和 ID-switch proxy。
4. 先做旧 checkpoint 的 val/test 与场景切片；证据支持后再短轮微调。
5. 新 checkpoint 通过 baseline、阈值校准、serving、单流和多流门禁后，再注册为新 candidate。

### P0：人工可信度仍为 0/60

`outputs/diagnostics/manual_review_cases.csv` 的 60 条样本尚未人工回填，当前 `manual_review_summary.json` 为 `pending`、`reviewed_cases=0`。代码不能替代对方向错误、大漂移、误拒绝、漏拒绝和 ID switch 的人工判断。回填后运行：

```powershell
py -3.11 scripts/summarize_manual_review_results.py --review-csv outputs/diagnostics/manual_review_cases.csv
py -3.11 scripts/generate_acceptance_report.py
```

### P1：坐标、接入和交付

- `HomographyProjector` 只有接口，尚无固定机位标定配置和真实 ground-plane 回归；无标定时只能声明 `pixel`。
- 尚缺上游检测回调/队列样例及启动、重试、reset、关闭契约。
- 直接使用 `MotionPredictionPipeline` 时，session/order 自动 reset 若由 tracker 抛出异常，生命周期状态的原子恢复仍需专项回归；多流服务层已有隔离与重建保护，但不能替代单 pipeline 契约测试。
- 尚缺 `pyproject.toml`、wheel/安装验证、依赖锁定和许可清晰的资产恢复流程；仅克隆 Git 不能复现 `full --strict`。
- 正式压力证据仍限于固定三流和本机资源；这不是生产容量或安全结论。

### P2：模型能力

数据与人工评估闭环后，再加入最近 K 个邻居的相对位置、速度和类别摘要，并评估多假设输出。当前 `spatial_tensor` 与 `recent_error` 仍需要后续阶段提供真实非零特征，不能仅凭接口存在宣称模型已经利用空间交互或误差反馈。

## 下一阶段起始指令

```text
请先阅读 D:\i-predictor\docs\HANDOFF.md，并检查 git status/diff，不要覆盖当前未提交改动。先完成并审查帧内 batch：运行 tests.test_serving_batch_inference 的 GREEN、tiny checkpoint batch-vs-sequential 数值等价、serving lifecycle 和 multistream 回归；随后独占重跑三场景 serving，确认 sunny_crowded 在不降 10 FPS 门槛下通过。然后重新运行 Task6 的 49 项定向测试、全部单测、core、full --strict 和 acceptance，按文件组提交 Task6。最后对 idsafe 计划草案做最终复审，再开始新数据版本；人工 0/60 仍是独立外部门禁。
```

## 恢复顺序

1. `git status --short --branch`、`git diff --check`，确认上述文件仍在且没有未知覆盖。
2. 只处理 batch 三个路径；先运行新单测，修复到 GREEN，再跑 lifecycle/multistream/core。不要先用性能报告代替正确性测试。
3. 对 batch commit 做规格和代码质量复审；独占重跑 serving regression。若 sunny 仍低于 10 FPS，保留失败并继续 profile，不改阈值或计时口径。
4. 回到 Task6 文件组，重跑 49 项定向测试、全单测和真实 suite；更新本文件中的“正在/未提交”措辞。
5. 独占执行 `health_check --profile full --strict --device auto` 和 acceptance；确认 no FAIL/SKIP，且报告不宣称生产/安全就绪。
6. 精确 stage Task6 文件并独立审查后提交；`datasets/`、`outputs/` 和权重保持 ignored。
7. 对 idsafe 计划做最终复审，通过后才实施 M2；旧数据、旧配置、旧 checkpoint 和旧报告均不得原地覆盖。

## 交接注意事项

- 正式 serving 使用 `--checkpoint-profile`，禁止绕过哈希和契约校验。
- `simple_iou` 保留为历史 baseline；center fallback 默认关闭。
- 不把公开视频 YOLO 伪标签称为人工真值或安全指标。
- 不把未标定像素轨迹解释为米制轨迹。
- 不原地覆盖历史数据包、配置、checkpoint 或回归报告。
- 本机验证优先使用 `py -3.11`。
