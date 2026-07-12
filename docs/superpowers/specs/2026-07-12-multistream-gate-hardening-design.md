# 多流服务与门禁真实性设计

日期：2026-07-12
所属里程碑：M1
状态：已授权执行

## 1. 目标

把当前未提交的共享模型多流 serving 从“自动门禁看似通过”提升为并发语义明确、行为证据充分、可作为正式里程碑提交的实现。

本里程碑只处理当前多流/ByteTrack 改动及其直接验收面，不提前修改数据版本、模型结构或发布 profile。

## 2. 当前问题

1. `close()` 清空 slot 后，先前已经排队等待 `slot.lock` 的更新仍可能继续推理。
2. 稳定性脚本没有向已有历史的流注入真实异常，不能证明跨流故障隔离。
3. 两轮可复现性只比较聚合 forward 次数和状态计数，无法发现逐流 track/lifecycle 污染。
4. `model_load_count` 是报告常量，不能证明只加载一份模型。
5. 空闲淘汰移除 slot 时没有显式 `pipeline.reset()`。
6. `runtime_stats()` 在释放服务锁后读取 slot 字段，不能保证服务级与逐流数据来自一致快照。

## 3. 关闭状态机

服务新增内部状态 `OPEN`、`CLOSING`、`CLOSED`，并使用 condition variable 协调已接纳调用。

`update()` 在服务锁下完成：

1. 仅 `OPEN` 可接纳。
2. 创建或取得 slot。
3. 增加服务级 admitted/in-flight 计数和 slot `in_flight`。
4. 离开服务锁，进入 slot 串行区。

`close()` 在服务锁下将状态从 `OPEN` 改为 `CLOSING`，随后等待服务级已接纳调用归零。新调用立即抛出 `MultiStreamServiceClosedError`。所有已接纳调用完成后，close 逐一 reset pipeline、清空 slot，并把状态设为 `CLOSED`。

`close()` 幂等；并发 close 调用等待同一关闭过程结束。关闭线程不得持有服务锁等待 slot lock，避免锁顺序死锁。

## 4. Slot 生命周期

统一内部销毁路径负责：

- 确认 slot 不再 in-flight。
- 在 slot lock 下调用 `pipeline.reset()`。
- 从服务表移除。
- 更新 removed 或 evicted 统计。

`remove_stream()`、空闲淘汰和 `close()` 都使用这一语义。首帧初始化失败的 pipeline 如果已经构造，也必须 reset 后释放；失败不占用容量。

## 5. 统计真实性

`PredictionModelRuntime` 在成功完成 checkpoint 读取、模型构造、state_dict 加载和 `eval()` 后，把实例 `_model_load_count` 从 0 增加到 1，并生成该进程内唯一的 `runtime_instance_id`。每个 pipeline 的统计都暴露它实际持有的 runtime ID；正式报告要求所有流只有一个唯一 ID。

服务统计新增：

- `service_state`。
- `admitted_updates` 或等价的当前服务级 in-flight 数。
- `close_wait_count`。
- `fault_injections` 与 `isolated_faults`（稳定性脚本层）。

普通 `runtime_stats()` 只用于在线观测：它在服务锁下复制服务拥有的计数与 slot 引用，释放服务锁后再逐流获取 pipeline 快照，并明确记录 `snapshot_started_at`、`snapshot_finished_at` 和 `snapshot_mode=live`，不声称跨流原子性。

正式门禁使用 `snapshot_quiescent()`：临时停止接纳新更新，等待已接纳调用归零，在无 slot 更新的状态下采集完整逐流快照，再恢复 `OPEN`；关闭流程则在 `CLOSING` 排空后、reset 前采集同等强度的 final snapshot。任何等待都通过 condition variable 完成，不能持有服务锁等待 slot lock。

## 6. 逐流可复现签名

每轮每个流生成规范化签名，至少包含：

- 处理帧数。
- 最终 session 和 reset 计数。
- 排序后的局部 track ID 集合。
- 每种 prediction status 数量。
- 量化后的最后历史点和未来轨迹摘要。
- 失败与拒绝计数。

签名使用稳定 JSON 序列化和 SHA-256。两轮相同输入必须逐流签名一致；报告同时保留可读摘要，不能只保留哈希。

## 7. 故障注入

正式多流稳定性运行在第一轮中选择一个已经产生历史的流，在指定帧注入一次确定性非法顺序或 pipeline 故障：

1. 目标流调用失败并按契约回到干净可重试状态。
2. 同一时间其他流继续成功处理。
3. 目标流用正确帧重试后恢复。
4. 其他流的 session、track ID 和统计不被 reset。

故障事件、预期异常类型、重试结果和跨流对照写入报告。配置必须明确启用故障注入；正式 strict 门禁要求至少一次成功隔离证据。

## 8. 测试设计

按 TDD 顺序增加：

1. 两个同流更新排队时调用 close：close 等待两者完成，返回后无继续推理。
2. close 开始后新 update 被拒绝。
3. 并发 close 幂等且无死锁。
4. idle eviction 与 remove 都调用一次 reset。
5. 注入的模型 loader 在成功服务构造中精确调用一次，所有 pipeline 报告相同的 `runtime_instance_id`；加载失败时服务构造失败且不能生成通过报告。
6. live snapshot 标记采集时间窗；quiescent snapshot 在并发更新排空后满足服务计数与逐流计数不变量。
7. 故障注入后目标流恢复、其他流签名不变。
8. 修改某一路 track/trajectory 摘要会让逐流复现门禁失败。
9. acceptance report 缺少故障隔离、逐流签名或真实 load 证据时判 fail。

目标测试通过后运行：

```powershell
py -3.11 -m unittest tests.test_multistream_serving tests.test_multistream_stability tests.test_acceptance_report
py -3.11 -m unittest discover tests
py -3.11 scripts/health_check.py --profile full --strict --device auto
git diff --check
```

## 9. 完成标准

- 上述并发与门禁测试均先红后绿。
- 多流稳定性报告包含逐流签名、真实故障隔离和真实模型加载证据。
- full strict 无 FAIL/SKIP。
- 独立代码审查无 Critical/Important 未解决项。
- 当前未提交多流、ByteTrack、验收和文档改动形成一个范围清晰的提交。

## 10. 非目标

- 本里程碑不创建 idsafe v2 数据包。
- 不训练或替换 checkpoint。
- 不实现跨流 batching。
- 不扩大到生产部署或安全认证。
