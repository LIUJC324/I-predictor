# 项目交接说明

更新时间：2026-07-13

## 一句话结论

`i-predictor` 当前定位是可运行、可复现、可继续验收的智驾轨迹预测研究原型，不是生产级或安全认证系统。M1 已实现共享单模型多流服务、关闭与故障恢复语义、逐流签名、静默快照、帧内 batch 推理、ByteTrack 实例级内部 ID 和 fail-closed 自动门禁，并完成 fresh strict/acceptance 收口。M2 idsafe 数据与 checkpoint 尚未实施，人工可信度仍为 `0/60`。

## 当前 Git 与里程碑语义

- 分支：`codex/research-prototype-release`。
- Task6 集成基线：`40e580b perf: 批量执行同帧轨迹推理`。
- 当前 HEAD 语义：本文件所在 Task6 提交在 `40e580b` 之上集成 ByteTrack 实例 ID、serving 质量值、strict health/registry 和配套文档；这是 M1 研究原型里程碑，不是 production release。
- `40e580b` 已完成同帧可预测轨迹的单次 batch forward；不包含跨帧或跨流 batch。
- `docs/superpowers/plans/2026-07-13-idsafe-data-checkpoint-closure.md` 是明确延期的 M2 计划，不属于 M1 Task6，不应随本提交 stage。
- `datasets/`、`outputs/`、checkpoint 和权重是本地/ignored 资产，不应直接提交。

## M1 已实现边界

1. `PredictionModelRuntime` 只加载一份模型，并报告真实 `runtime_instance_id`、`model_load_count`、forward 与 failure 计数。
2. `MultiStreamPredictionService` 为每路流隔离 tracker、lifecycle 和锁；同流更新串行，跨流可并发，关闭会阻止新请求并排空已接纳操作。
3. 首帧失败不泄漏容量；移除、空闲淘汰和关闭均 reset pipeline；异常流可恢复或被隔离，不会重置其他流。
4. `snapshot_quiescent()` 停止新接纳并等待在途操作归零，正式门禁据此校验服务级和逐流 runtime 身份与计数。
5. 三流门禁向已有历史的固定流注入真实 `FrameOrderError`，验证目标流重试、同轮其他流成功、跨流 reset 不变，并比较两轮逐流签名。
6. 同帧可预测轨迹由一次 batched forward 完成；no-predict 轨迹不进入 forward，异常仍沿既有整帧恢复路径传播。
7. ByteTrack 内部 ID allocator 属于每个 backend 实例；创建其他 manager 或 class backend 不会重置既有实例，也不会修改 Ultralytics `BaseTrack._count`。
8. 正式三场景 serving 同时要求 `tracker_is_byte_track=1.0` 与 `byte_track_instance_scoped_ids=1.0`；缺失、零值、非有限值、布尔值或非法类型均 fail closed。
9. `health_check --profile full --strict` 包含真实三流门禁；缺少三路 frames、registry、候选 checkpoint 或配置时严格模式失败，普通 full 才允许 skipped。

## 2026-07-13 新鲜验证证据

已按独占、串行方式运行：

- Task6 定向测试：`49/49` 通过。
- 全部单测：`158/158` 通过。
- 三场景 serving：`pass`；crowded `76.50 FPS`、dark `64.87 FPS`、sunny `39.43 FPS`，未修改原门槛或计时口径。
- 单流稳定性：`pass`；`2250/2250` 帧，`207.66 FPS`，RSS 峰值增长 `4.10 MB`。
- 三流稳定性：`pass`；`1956/1956` 帧，`174.13 FPS`，RSS/GPU 峰值增长 `7.05/1.45 MB`。
- 多流 runtime：`model_load_count=1`、唯一 runtime identity、`inference_calls=1540`。
- fault accounting：injection/isolated/recovery=`1/1/1`，unexpected error=`0`；观测异常为预期 `FrameOrderError`。
- 三条流的 cycle 0/1 SHA-256 均逐流一致；最终快照为 `quiescent`，`active_operations=0`。
- full strict：exit `0`，health `ok`，9/9 checks 全部 `ok`，`failed=0`、`skipped=0`；其中内嵌全量单测为 `158/158`。
- acceptance：`ready_with_warnings`；除人工核验结果 `warning`（`0/60`、`pending`）外，其余 14 个检查均为 `pass`。

正式产物位置：

- `outputs/diagnostics/health_check.json`
- `outputs/diagnostics/acceptance_report.json`
- `outputs/diagnostics/serving_regression_public_v2_bytetrack/serving_regression_report.json`
- `outputs/diagnostics/stream_stability_public_v2_bytetrack/stream_stability_report.json`
- `outputs/diagnostics/multistream_stability_public_v2_bytetrack/multistream_stability_report.json`
- `outputs/diagnostics/manual_review_summary.json`

## idsafe 边界与 M2 状态

当前 `public_video_v2_bytetrack` 数据包和 `run_20260710_201437` checkpoint 都生成于实例级 ID 契约落地之前。它们可继续作为历史 candidate 与回归资产，但不是 idsafe 数据/权重，当前自动门禁通过也不能追溯性地改变这一事实。

M2 尚未实施。后续必须新建数据与 checkpoint 版本，不得原地覆盖历史资产：

1. 新 manifest 记录 tracker backend version、实例 ID 契约、源 frames/config hash 和派生 provenance。
2. 从冻结 frames 重建 samples，继续按源 pack `usage` 做 session 级划分。
3. 独立比较样本数、类别分布、短轨迹、velocity jump、ID-switch proxy 与场景切片。
4. 先评估旧 checkpoint，再按预先固定的选择规则决定是否训练与注册新 candidate。
5. 新 checkpoint 必须重新通过 registry、baseline、阈值、serving、单流和多流门禁。

## 仍未闭环的问题

### P0：人工可信度为 0/60

`outputs/diagnostics/manual_review_cases.csv` 的 60 条样本尚未人工回填。代码和 proxy 指标不能替代对方向错误、大漂移、误拒绝、漏拒绝和 ID switch 的人工判断。完成回填后运行：

```powershell
py -3.11 scripts/summarize_manual_review_results.py --review-csv outputs/diagnostics/manual_review_cases.csv
py -3.11 scripts/generate_acceptance_report.py
```

### P1：坐标、接入与交付

- `HomographyProjector` 只有接口，尚无固定机位标定配置和真实 ground-plane 回归；无标定时只能声明 `pixel`。
- 尚缺上游检测回调/队列样例及完整启动、重试、reset、关闭契约。
- 仅克隆 Git 不能复现 `full --strict`：本地数据、checkpoint 与诊断资产仍需独立恢复。
- 尚缺 `pyproject.toml`、wheel/安装验证、依赖锁定和许可清晰的资产交付流程。
- 压力证据仅覆盖固定三流与当前机器；这不是生产容量或安全结论。

### P2：模型与吞吐能力

- 当前 serving 的 `spatial_tensor` 与 `recent_error` 仍为零输入；不能仅凭模型接口宣称已经利用真实空间交互或误差反馈。
- 当前优化只做帧内 batch；跨流 batch、更长持续运行和更高并发资源预算仍未实现。
- 数据与人工评估闭环后，再评估邻居交互和多假设输出。

## 下一阶段起始指令

```text
请先阅读 D:\i-predictor\docs\HANDOFF.md，确认 M1 Task6 提交和 fresh health/acceptance 产物。不要覆盖历史 public_video_v2_bytetrack 数据、run_20260710_201437 checkpoint 或发布 profile；它们早于实例级 ID 契约，不是 idsafe。先审查并批准延期的 M2 idsafe 计划，再按新版本路径重建数据、独立评估并决定是否训练。人工核验仍为 0/60，必须作为独立可信度门禁保留；不要宣称生产或安全就绪。
```

## 交接注意事项

- 正式 serving 使用 `--checkpoint-profile`，禁止绕过哈希、契约和 fallback 门禁。
- `simple_iou` 保留为历史 baseline；center fallback 默认关闭。
- 不把公开视频 YOLO 伪标签称为人工真值或安全指标。
- 不把未标定像素轨迹解释为米制轨迹。
- 不原地覆盖历史数据包、配置、checkpoint 或回归报告。
- 本机验证统一使用 `py -3.11`。
