# 帧内批量轨迹推理实施计划

日期：2026-07-13

## 问题与目标

当前 `MotionPredictionPipeline.update()` 对同一帧的每条可预测轨迹分别执行一次 batch=1 model forward 和 GPU-to-CPU 同步。高密度 `sunny_crowded` 场景每 216 帧触发约 1970 次 forward，独占 CUDA 仅约 7.37 FPS，无法满足既有 10 FPS serving gate。

目标是在不修改模型、checkpoint、no-predict 规则、坐标语义或门槛的前提下，把同一帧所有 `status=ok` 轨迹合并成一个 model batch，并一次性把输出张量转回 CPU。不同帧、不同 stream 的 lifecycle/tracker 状态仍保持原契约；共享 runtime 继续用 forward lock 串行保护。

## 不变量

1. 每个 active track 仍恰好输出一个 `TrajectoryPrediction`，顺序与 tracker 的 active-track 顺序一致。
2. `history_too_short`、`track_too_young`、`large_bbox`、`velocity_jump` 不进入 model forward，future 为空。
3. `high_uncertainty`、agent-centric、pixel、ground-plane、fusion weights、velocity 和 metadata 与单轨路径数值等价。
4. 任一编码/forward/解码异常仍使整帧失败，并由现有 pipeline error path reset；不得返回部分结果。
5. 一个帧中有 N>0 条可预测轨迹时 `model_runtime.inference_calls` 增加 1；N=0 时不增加。
6. 多流只共享只读模型 runtime，不引入跨流 batch 或新的可变共享状态。

## Task 1：先写批量行为失败测试

**新增文件**

- `tests/test_serving_batch_inference.py`

测试使用可记录输入 shape 的 fake runtime 和确定性 fake output，覆盖：

- 3 条可预测轨迹只调用一次 forward，batch 维为 3；
- 可预测与 no-predict 混合时只 batch 可预测子集，最终顺序不变；
- 全部 no-predict 时 forward 调用为 0；
- batched future/velocity/uncertainty/fusion weights 按正确 batch index 回填；
- `high_uncertainty` 仅拒绝对应轨迹；
- agent-centric ego reference 各轨独立，不串用；
- output 含 NaN/Infinity 时保持现有有限值处理；
- batch forward 异常不返回部分结果，生命周期 failure/reset 契约由既有测试继续验证。

运行并确认 RED：

```powershell
py -3.11 -m unittest tests.test_serving_batch_inference -v
```

预期失败原因：当前 pipeline 每轨调用 `_predict_track()`，不存在一次 batch forward。

## Task 2：最小批量实现

**修改文件**

- `src/serving/pipeline.py`

实现 `_predict_tracks(histories)`：

1. 先为每条 history 计算 status、history output、quality 和 metadata。
2. 立即构造所有非 `ok` 输出并保留原 index。
3. 对 `ok` 子集分别编码 history/quality/ego ref，使用 `torch.cat` 形成 `[B,H,D]` 和 `[B,Q]`。
4. 一次创建 `[B,C,S,S]` spatial zeros 和 `[B,4]` recent-error zeros。
5. 调用一次 `model_runtime.forward()`。
6. 对 future points、velocities、uncertainty 和每个 fusion weight 各执行一次 `detach().float().cpu()`，再按 batch index 解码。
7. 将结果写回原 index，并在返回前断言没有空槽。

保留 `_predict_track(history)` 作为兼容的单轨 wrapper，内部调用 `_predict_tracks([history])[0]`。`update()` 改为收集 active histories 后调用一次 `_predict_tracks()`。

## Task 3：数值等价与回归

在 `tests/test_serving_batch_inference.py` 使用真实 tiny deterministic checkpoint，比较：

- 一次 `_predict_tracks([a,b,c])`；
- 三次 `_predict_track(a/b/c)`。

对所有结构化字段做严格相等，对浮点数组使用明确 tolerance；比较 pixel 和 agent-centric 两种配置。然后运行：

```powershell
py -3.11 -m unittest tests.test_serving_batch_inference tests.test_serving_pipeline_lifecycle tests.test_multistream_serving -v
py -3.11 scripts/health_check.py --profile core
```

## Task 4：真实性能与稳定性验收

所有命令独占运行，不与单测或其他 GPU 任务并行：

```powershell
py -3.11 scripts/run_serving_regression_suite.py --config configs/serving_regression_public_v2_bytetrack.yaml --device auto
py -3.11 scripts/run_stream_stability_test.py --config configs/stream_stability_public_v2_bytetrack.yaml --device auto
py -3.11 scripts/run_multistream_stability_test.py --config configs/multistream_stability_public_v2_bytetrack.yaml --device auto
```

通过条件：

- 三场景全部 pass，`sunny_crowded >= 10 FPS`，不改 config threshold；
- prediction count、status count、逐流 SHA-256 与批量前基线一致；若浮点舍入导致签名变化，必须证明两轮新签名一致并单独记录旧/新数值 tolerance，不能删除轨迹字段；
- 单流与多流资源/故障/identity/quiescent 门禁继续通过；
- runtime inference call 数下降符合“每帧最多一次”，但不把次数下降本身当作正确性证据。

若真实 CUDA 仍低于 10 FPS，停止并保留失败报告，继续 profile；不得更改计时口径或降低门槛。

## Task 5：提交与独立审查

```powershell
git add docs/superpowers/plans/2026-07-13-frame-batched-serving.md src/serving/pipeline.py tests/test_serving_batch_inference.py
git diff --cached --check
git commit -m "perf: 批量执行同帧轨迹推理"
```

提交后做规格复审和代码质量复审，重点检查 batch index、坐标 ref、partial failure 和共享 runtime 语义。
