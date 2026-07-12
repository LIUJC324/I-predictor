# 完整研究原型发布包总体设计

日期：2026-07-12
状态：已授权执行
决策方式：用户确认最终交付边界，并授权后续由 Codex 自主规划，不再逐项询问。

## 1. 目标与边界

最终交付物是一个可安装、可复现、可审计、可接入、可展示/答辩的人车轨迹预测完整研究原型发布包。

交付必须证明以下能力：

1. 从标准化检测帧构建版本化轨迹预测数据。
2. 使用可追溯的 tracker、特征 schema 和 checkpoint 完成训练、评估与推理。
3. 在单流和多流场景中保持 tracker、session 和故障状态隔离。
4. 对输入不足、异常运动和高不确定度输出明确的 no-predict 状态。
5. 在未标定场景明确输出像素坐标，在有标定样例中验证 ground-plane 转换。
6. 通过自动门禁、人工核验和干净环境恢复共同形成验收证据。
7. 以 Python 包、命令行入口、上游接入样例、资产清单和展示材料构成发布包。

明确不纳入本轮交付：

- 生产级智驾部署与安全认证。
- 重新训练上游 RGB/T 检测器。
- 端到端联合检测与预测。
- 无监督在线模型自进化。
- 在证据不足时直接替换主干模型。

所有文档和报告必须持续声明这些非目标，不能把公开视频伪标签、proxy 指标或自动门禁解释为安全认证。

## 2. 当前基线

当前权威状态以 `codex/research-prototype-release` 工作树为准：

- 分支从 `main@3b32965` 建立，保留已有 18 个本地提交。
- 工作树包含尚未提交的共享模型多流 serving、ByteTrack 实例级 ID 隔离和三流稳定性门禁。
- `py -3.11 scripts/health_check.py --profile core` 当前通过 3/3 检查。
- 最近一次 `py -3.11 scripts/health_check.py --profile full --strict --device auto` 通过 9/9 检查和 98 项单测。
- 自动验收仍是 `ready_with_warnings`，人工核验为 0/60。
- 现有严格门禁依赖本地被忽略的数据与 checkpoint，干净克隆不能复现。
- 在线 pipeline 的 `spatial_tensor` 和 `recent_error` 仍为全零，不能被描述为真实在线空间/演进输入闭环。

当前绿色结果只能作为起点；已知门禁盲区、版本不一致和缺失证据必须在最终验收前消除。

## 3. 路线选择

### 方案 A：交付闭环优先（采用）

先修正当前多流里程碑和验收真实性，再完成数据—权重—serving 一致性、人工核验、真实模型输入、系统接入与发布打包。每个阶段都形成独立、可回退、可验证的交付单元。

### 方案 B：模型能力优先（不采用）

先增加邻居交互和多假设输出。它可能更快产生展示变化，但会建立在未闭环的数据版本、人工评估和在线特征上，难以判断真实收益。

### 方案 C：包装当前状态（不采用）

先制作安装包和发布文档。它能较早分发，却会把多流门禁假阳性、数据/实现不一致和全零特征输入固化进发布版本。

## 4. 总体架构

在线数据流：

```text
上游检测回调 / FrameDetections JSONL
  -> 输入契约与顺序校验
  -> 每路独立 tracker + StreamLifecycle
  -> 统一 FeatureBuilder
  -> 共享只读 PredictionModelRuntime
  -> uncertainty / no-predict 判定
  -> 坐标转换
  -> TrajectoryPrediction + 逐流统计 + 审计事件
```

离线数据流：

```text
冻结 frames
  -> 带 backend/schema 契约的派生数据包
  -> session 级 train/val/test 划分
  -> 训练或候选 checkpoint
  -> checkpoint registry
  -> baseline / scene slice / uncertainty / serving 回归
  -> 单流与多流稳定性
  -> 人工核验
  -> 发布候选
```

离线训练与在线 serving 必须使用同一份 tracker 契约、特征 schema、坐标系和 checkpoint profile。任何不一致都必须在注册表或门禁阶段失败，不能静默降级。

## 5. 组件职责

### 5.1 数据契约

`FrameDetections`、`MotionPredictionSample` 和 `TrajectoryPrediction` 继续作为稳定边界。新增字段保持向后兼容，并通过显式 schema/version 标识解释方式。

输入缺失分为三类：

- 必需字段缺失：拒绝整帧并保持流可重试。
- 可选真实特征缺失：使用显式 mask 或声明的降级 profile。
- 历史不足或质量不可靠：输出结构化 no-predict，未来轨迹保持为空。

### 5.2 Tracker 与数据版本

冻结 frames 是不可变来源。不同 tracker 类型、backend 版本、实例 ID 语义或生命周期参数必须生成新的目标数据包，禁止原地覆盖历史数据。

派生 manifest 至少记录：

- 源配置和源 frames SHA-256。
- tracker 类型、backend 包版本和项目 adapter 版本。
- `byte_track_instance_scoped_ids` 等行为契约。
- 完整 tracker 参数。
- clip 级样本数、类别、短轨迹、velocity jump 和 ID-switch proxy。
- session split 与 usage 继承结果。

### 5.3 特征构建

新增统一 FeatureBuilder 边界，负责从历史观测、检测元数据和可选上游特征生成：

- history states。
- spatial tensor。
- quality features 与缺失 mask。
- recent error / evolution state。

正式 profile 不允许静默以全零 `spatial_tensor` 或 `recent_error` 冒充真实输入。兼容旧 checkpoint 时必须使用命名明确的 legacy profile，并在输出 metadata 和报告中暴露降级状态。

新真实特征版本必须新建 data schema、重新训练候选 checkpoint，并与旧 checkpoint 做相同数据划分下的对比；不通过门禁则保留旧默认值。

### 5.4 模型运行时

`PredictionModelRuntime` 只负责一次加载、设备选择、受保护 forward 和可验证统计。模型在 serving 生命周期内保持只读。

第一版继续使用 forward 锁串行保护共享模型；跨流 batching 仅作为后续优化，不进入当前正确性关键路径。

`model_load_count` 必须来自真实构造/加载路径，而不是报告常量。加载失败、forward 失败和设备 fallback 都进入可审计统计。

### 5.5 多流编排

每个 `stream_id` 拥有独立 pipeline、tracker、StreamLifecycle、顺序状态和串行锁。不同流共享的只有只读模型运行时。

关闭状态机采用：`OPEN -> CLOSING -> CLOSED`。

- `OPEN`：允许接纳新更新。
- `CLOSING`：原子拒绝新更新，等待已接纳更新排空。
- `CLOSED`：reset 并移除全部流；后续调用确定性失败。

`close()` 默认采用排空语义，不引入难以验证的线程取消。空闲淘汰和显式移除都必须在离开服务前调用 `pipeline.reset()`。

### 5.6 坐标转换

无标定时只允许 `pixel` 或明确的 `agent_centric`。`ground_plane` 必须绑定版本化 homography 配置、已知点映射测试、可逆性/退化检查和固定回归样例。

输出不得暗示未经标定的米制距离或安全风险结论。

### 5.7 评估与证据

正式验收每次写入独立 run 目录，并生成一个 evidence manifest，记录：

- Git revision 和 dirty 状态。
- Python、Torch、Ultralytics、NumPy、lap 等版本。
- 命令、配置、运行时间、设备与退出码。
- 输入资产路径、SHA-256 和 checkpoint resolution。
- 单测、baseline、场景切片、serving、稳定性和人工核验结果。

`latest` 只能作为便利索引，不能覆盖历史证据。验收报告必须验证所需 gate 名称、状态、run 一致性和证据新鲜度。

## 6. 错误处理与并发不变量

必须持续满足：

1. 同一流更新串行，跨流 tracker/lifecycle 不共享可变状态。
2. 新流首帧失败不占用容量。
3. 单流异常只清理该流，并允许同一帧重试。
4. 跨 session 默认 reset；重复或倒退 frame index/timestamp 默认报错。
5. 关闭开始后不再接纳新更新；关闭返回后没有后台推理继续运行。
6. 空闲淘汰、remove 和 close 都显式 reset pipeline。
7. 在线统计明确标记采集时间窗；正式验收使用停止接纳并排空后的 quiescent 快照，避免跨锁死锁或混合时点假证据。
8. checkpoint、tracker、坐标和 schema 契约不匹配时 fail closed。
9. 输出中的数值必须有限；无效模型输出转为错误或 no-predict，不写入 NaN/Infinity JSON。

## 7. 测试与验收设计

### 7.1 测试层级

- 单元测试：数据 schema、特征构建、metrics 精确值、坐标、tracker、registry、状态机。
- 真实 pipeline 集成测试：使用确定性 tiny checkpoint，连续输入足够历史帧并至少生成一条 `ok` prediction。
- 并发测试：close 排空、同流排队、跨流故障、首帧失败、容量和淘汰。
- 数据门禁：manifest 契约、哈希、session split、类别覆盖和 tracker 诊断差异。
- 模型门禁：ADE/FDE、常速度 baseline、场景切片、uncertainty、旧/新数据交叉评估。
- serving 门禁：三场景、单流 soak、多流 soak、逐流可复现签名和资源预算。
- 人工门禁：60/60 核验完成、标签合法、critical error 指标明确。
- 发布门禁：干净环境安装、最小资产恢复、真实 checkpoint 推理和文档命令复验。

### 7.2 测试驱动要求

所有行为修改遵循 red-green-refactor：先写能因缺失行为而失败的测试，记录预期失败，再做最小实现并运行目标测试和相关回归。配置/文档机械变更可以不单独制造失败测试，但必须由相应审计命令验证。

### 7.3 最终验收条件

最终发布候选必须同时满足：

1. 工作树干净，所有正式改动位于专用分支的可审计提交中。
2. `py -3.11 scripts/health_check.py --profile core` 通过。
3. `py -3.11 scripts/health_check.py --profile full --strict --device auto` 无 FAIL/SKIP。
4. idsafe 数据、checkpoint registry、serving profile 和实际 tracker 契约一致。
5. 真实 pipeline、单流和多流测试覆盖关键行为，而非仅依赖 fake pipeline 或聚合计数。
6. 人工核验完成且报告不再处于 pending；结果和风险原样披露。
7. 干净目录可安装包，按资产清单恢复后可运行真实 checkpoint 样例与严格门禁。
8. 上游接入样例和 ground-plane 样例可复现。
9. 展示材料、指标表、版本矩阵、已知限制与非安全认证声明一致。

## 8. 发布构成

源码发布包包含：

- `pyproject.toml` 与明确的 Python 版本范围。
- 核心包、CLI、配置、测试和文档。
- 最小无私有数据 serving 样例。
- 资产 manifest、恢复/校验命令和许可证记录。
- checkpoint registry 中可发布 profile 的 SHA-256、生命周期与已知风险。
- 最终验收 evidence manifest、展示入口和 handoff。

本地实验工作区继续保留完整 `datasets/`、`outputs/` 和训练权重，但不直接提交 Git。无法合法再分发的资产必须提供可重建 recipe，不能伪装为随包可用。

## 9. 分阶段交付

### M0：保护现状与基线

建立专用分支，保存工作树清单，验证 core 基线。完成标准：分支隔离且未丢失任何既有改动。

### M1：多流与门禁真实性

修复 close 竞态、真实故障注入、逐流签名、真实加载计数、reset 和原子统计。完成标准：目标并发测试、全部单测和 full strict 通过，当前里程碑形成清晰提交。

### M2：idsafe 数据—权重闭环

建立 `public_video_v2_bytetrack_idsafe_v2`，重新派生、划分和评估；只有证据支持才短轮微调并注册新 candidate。完成标准：数据/实现/registry/serving 契约一致，旧版本仍可复现。

### M3：核心推理与环境真实性

补 Python 3.11 preflight、隔离报告目录、tiny checkpoint 真实 pipeline、dataset/metrics/coordinate/有限值测试。完成标准：标准入口能证明真实推理而不覆盖历史证据。

### M4：真实特征输入

设计并实现版本化 FeatureBuilder，建立非零空间与 recent-error 输入的数据/训练/serving 闭环。完成标准：新候选与旧 baseline 同条件评估，未通过则不替换默认 profile。

### M5：人工可信度

完成 60 条人工核验并生成结果汇总。完成标准：无 pending/非法标签，critical error 和场景风险进入 acceptance report。

### M6：坐标与上游接入

补固定 homography 样例、ground-plane 回归、检测回调/队列 adapter 和生命周期示例。完成标准：像素与地面坐标边界、启动/重试/reset/关闭契约可复现。

### M7：可安装性与资产恢复

补 pyproject、依赖约束、资产 manifest、恢复脚本和最小真实样例。完成标准：新目录从零安装和恢复验证成功。

### M8：模型能力增强

在 M2–M7 证据稳定后评估轻量邻居上下文，再决定是否做多假设输出。完成标准：自动指标与人工门禁共同通过才进入正式 profile。

### M9：最终发布审计

在干净环境逐要求核对，运行全部门禁，生成最终 handoff、版本矩阵和展示说明。只有所有纳入范围的要求都有当前证据时，才把总体目标标记完成。

## 10. 风险控制

- 已有未提交改动视为受保护成果，不 reset、不 checkout 覆盖。
- 历史数据包、checkpoint、配置和报告不原地覆盖。
- 任何单指标改善都不能替代固定组合门禁。
- 默认 profile 仅在所有适用门禁通过后更新。
- 人工判断不能由代码、proxy 或模型自动代填。
- 合规或外部资产不可得时，继续完成其他里程碑，并把缺失项留为显式发布阻塞项。

## 11. 设计决议

本设计采用交付闭环优先、证据驱动、向后兼容和 fail-closed 原则。用户已授权 Codex 在该边界内自主规划与实施，因此后续无需逐节请求批准；任何会扩大到生产部署、安全认证、私有资产发布或不可逆外部操作的事项仍不在授权范围内。
