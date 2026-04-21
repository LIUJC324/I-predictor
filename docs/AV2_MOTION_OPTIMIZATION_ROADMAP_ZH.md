# Argoverse 2 运动预测训练：问题诊断与优化路线图

本文档整理当前 AV2 Motion Forecasting → `motion` JSONL → `train_motion_predictor.py` 链路中的主要问题与建议优化顺序，便于迭代与评审。

---

## 1. 背景与现象

- 训练脚本的验证指标为 **ADE / FDE**：在 `target_points` 与预测点之间做 **逐时刻 L2 距离**（见 `src/prediction/metrics.py`）。
- 曾观察到：**训练损失持续下降**，但 **验证 ADE/FDE 数值很大且 epoch 间波动明显**；**`velocity_l1` 相对稳定、量级较小**。
- 在未对齐坐标系与任务设定前，不宜将上述现象简单归结为「模型泛化能力差」。

---

## 2. 根因诊断（按优先级）

### 2.1 坐标系：全局地图坐标 vs agent-centric（高优先级）

**现状**：`scripts/convert_av2_motion_forecasting_to_motion_jsonl.py` 将 parquet 中的 `position_x`、`position_y`（及 `velocity_x`、`velocity_y`、`heading`）**直接写入** `TrackObservation`，未做以历史末帧为中心的平移/旋转。

**依据**：Argoverse 2 Motion Forecasting 中物体状态在 **地图/全局坐标系** 下给出；公开方案普遍在预处理阶段将轨迹变换到 **agent-centric**（常以历史最后一帧为原点，并按该帧朝向旋转），使网络学习局部运动而非在数千米尺度上回归绝对位置。

**后果**：

- ADE/FDE 在 **全局 (x,y)** 上计算时，数值可天然达到 **数百量级**，与论文/排行榜中常见的 **米级** 指标 **不可直接对比**。
- 速度分量若仍在物理合理量级（m/s），可出现 **位置误差极大、而 `velocity_l1` 仍较小** 的割裂现象。

### 2.2 数据规模与划分（中优先级）

- 使用 `data.max_samples` 蓄水池子集时，**有效训练多样性**低于全库；`split_mode: by_session` 下验证集由整段 session 构成，**验证估计方差**可能较大，表现为 FDE 曲线抖动。
- `spatial_context` 在 AV2 转换结果中多为占位信息，**场景几何（地图/车道）未进入模型**，预测难度偏高、对历史序列依赖更强。

### 2.3 模型容量与训练策略（在 P0 完成后再评估）

- 当前配置中 `hidden_dim` 等相对紧凑；学习率调度、早停、梯度裁剪等 **需在坐标与指标可信后再系统调参**，否则难以判断改进来源。

---

## 3. 优化路线图（分阶段）

### P0 — 坐标与指标对齐（必做，预期收益最大）

| 项 | 说明 |
|----|------|
| Agent-centric 变换 | 以 `history[-1]` 的 `(center_x, center_y)` 为原点，对 history/future 的位置做平移；按该帧 `heading` 做 2D 旋转，使朝向与固定轴对齐（与常见 AV2 预处理一致）。 |
| 速度一致旋转 | 将 `(velocity_x, velocity_y)` 变换到同一局部坐标系，避免位置与速度混用不同参考系。 |
| 盒与角（可选） | 旋转后更新 `angle`（如减去末帧 heading）、必要时调整宽高语义与模型输入约定一致。 |

**实现位置（二选一即可）**：

1. **转换脚本**：在 `convert_av2_motion_forecasting_to_motion_jsonl.py` 中写出已是局部系的 JSONL（训练加载快、数据一致）。
2. **数据集在线变换**：在 `src/prediction/dataset.py` 的 `__getitem__`（或专用 collate 前处理）中变换，免重扫全库、逻辑集中。

**验收**：同一指标下，ADE/FDE 应进入 **可与常速基线、文献量级对照** 的范围（具体米数取决于 horizon 与难度），而不应长期停留在数百的全局尺度误读。

### P1 — 数据与实验协议

| 项 | 说明 |
|----|------|
| 训练/验证数据来源 | 主训练优先使用 **官方 train** 划分；验证使用 **val**，与社区评测习惯一致。 |
| 子采样与复现 | 增大 `max_samples` 或使用预生成子集 JSONL；固定 `val_sessions` 或固定种子并记录 session 列表，降低验证方差、便于对比实验。 |
| 基线 | 在同一套坐标变换与指标上实现 **常速（constant velocity）基线**，用于判断模型是否强于「不训练」下界。 |

### P2 — 训练策略（坐标对齐后再做）

- 学习率调度（如 cosine / OneCycle）、warmup、梯度裁剪。
- 依赖可信验证指标使用 **早停** 或明确以 **best FDE** 选模。
- 在局部系下再扫 `lr`、`weight_decay`、`point_loss_weight` / `velocity_loss_weight`。

### P3 — 模型与场景信息（中长期）

- 在显存允许下适度增大 `hidden_dim` 或调整网络深度（需在 P0 之后才有可比性）。
- 若要对齐强 AV2 结果：将 **地图/车道或矢量化场景** 接入 `spatial_tensor` 或等价分支，当前 AV2 转换中该部分基本未利用。

---

## 4. 建议执行顺序（最短路径）

1. **落地 P0**（agent-centric + 速度旋转 + 与现有 `state_dim` 字段一致），用小 JSONL **烟测** 一条 batch 的数值范围。
2. **跑常速基线** 与当前模型 **同一 val 划分、同一指标**。
3. 再迭代 **P1（数据量与划分）** 与 **P2（调度与正则）**。
4. 有明确收益需求时再上 **P3**。

---

## 5. 相关代码与配置索引

| 路径 | 说明 |
|------|------|
| `scripts/convert_av2_motion_forecasting_to_motion_jsonl.py` | AV2 parquet → motion JSONL；当前为全局坐标直出。 |
| `src/prediction/dataset.py` | JSONL 加载与张量编码；可插入在线坐标变换。 |
| `src/prediction/metrics.py` | ADE/FDE 定义（L2，与坐标系强相关）。 |
| `scripts/train_motion_predictor.py` | 训练、`by_session` 划分、`max_samples` 与日志。 |
| `configs/av2_motion_predictor.yaml` | AV2 主训示例配置。 |

---

## 6. 文档维护

- 若在仓库中实现 P0，请在提交说明中注明 **变换公式与参考系约定**（原点、旋转方向、角速度是否使用等），并更新本节或附录中的「验收标准」实测范围。
- 本文档侧重 **方向与优先级**；具体超参与 `epochs`、`max_samples` 以当时算力与实验记录为准。
