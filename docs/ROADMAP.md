# i-predictor 路线图

面向「智能驾驶相关场景中的人、车轨迹预测」的长期路线与阶段划分；**按周可落地的执行表**见 **`docs/PLANNING.md` §8**；Checkpoint 选择与实拍 A/B 见 **`docs/CHECKPOINT_MATRIX.md`**；离线 eval 数值快照见 **`docs/EVALS_REGRESSION_SNAPSHOT.md`**。公开数据上的主训/辅训/消融与划分说明见 **`docs/MOTION_PREDICTOR_TRAINING_STAGES_ZH.md`**。

---

## 项目边界

本项目不负责重新实现多模态检测器。  
本项目负责把外部检测结果转成：

- 连续轨迹
- 时空融合特征
- 自适应演进预测
- 未来运动结果

---

## 系统主链路

`Detection Source -> Tracking -> Temporal/Spatial/Quality Encoding -> Evolution Gate -> Future Trajectory`

落地架构与脚本对应关系见 **`docs/MODEL_SYSTEM_ARCHITECTURE.md`**（含 mermaid 总览）。

---

## 当前可复现模型（工程现状）

### 上游与数据接入（可替换）

- 帧级检测：`YOLO`（Ultralytics）、`RGB-T` 结果、KITTI tracking 标签等，经各 `convert_*` / `prepare_*` 脚本汇入 **FrameDetections / motion JSONL**。
- 公开运动预测数据：**Argoverse 2 Motion Forecasting**（Parquet → JSONL）、**KITTI tracking**、**MOTChallenge** 等，用于主训、辅训或域迁移实验。

### 本项目已落地模块

1. **`SimpleTrackManager`**：轻量 tracking-by-detection；原型与离线构样本可用，生产级智驾需评估替换或增强（见 `PLANNING.md` §3.3）。
2. **`TransformerFusionPredictor`**：Transformer 时序编码 + 空间（patch）+ 质量 + 演进门控 + 双分支预测头；支持 `agent_centric` 等与 AV2 对齐的训练配置。
3. **训练与评测**：`scripts/train_motion_predictor.py`，`MotionPredictionDataset`，`by_session` 划分，`scripts/eval_motion_predictor.py`（离线指标）。
4. **演示链路**：`scripts/demo_motion_predictor.py`（单样本）；`scripts/generate_model_effect_video.py`（视频 + 检测 + 跟踪 + 轨迹叠画）。**注意**：checkpoint 训练域（如 AV2 agent-centric 与 KITTI 像素域）须与展示数据一致，否则仅作定性参考。

---

## 智驾场景目标定义（摘要）

在固定或可配置的 **预测时长、时间步长、坐标系** 下，对 **行人、车辆等** 多类别交通参与者输出 **未来轨迹（及建议的不确定度/解释）**，并能接入 **自车视角视频或检测流**。完整目标表、验收维度与单目标/多目标边界见 **`docs/PLANNING.md` §1～§3**。

---

## 演进阶段（与 PLANNING 对应）

### Stage A — 数据与训练闭环（已基本达成，持续维护）

- 独立目录、数据结构、`MotionPredictionDataset`、多数据源 JSONL、`train_motion_predictor.py`、checkpoint 与日志产物。
- **下一步维护**：配置与文档同步、小样本 smoke 与全量实验配置分层。

### Stage B — 域对齐与可验收基线（进行中 / P0）

- 明确 **训练域 ↔ 部署域**（像素车载 vs 地图米制）；建立 **KITTI/MOT/自采** 等与 `generate_model_effect_video` 一致的权重与指标对照。
- 固定回归评测与 val session；减少「仅实拍观感」作为唯一依据。

### Stage C — 观测质量与跟踪鲁棒（P0～P1）

- 质量特征实值化；跟踪器升级或插件化；track 生命周期与预测缓存策略文档化。

### Stage D — 场景与交互（P1）

- 邻域多目标上下文、扩大感知野或弱地图/BEV 特征；分层评测子集。

### Stage E — 产品化与对接（P2）

- 服务接口、延迟与版本发布；多假设/安全降级与规划栈对接（以业务需求为准）。

各阶段**具体任务、风险与脚本映射**见 **`docs/PLANNING.md` §4～§6**。

---

## 第一版最小算法定义（仍然成立）

### 输入

- 历史 `N` 帧目标状态
- 当前局部图像 patch（或占位）
- 模态质量与检测质量特征
- 最近若干步预测误差（可占位）

### 输出

- 未来 `K` 步轨迹点
- 可选未来速度、不确定度、融合权重

### 算法核心

1. 时序编码器提取运动动态  
2. 空间编码器提取邻域环境  
3. 质量编码器提取观测可靠性  
4. 演进门控动态融合  
5. 预测头输出未来轨迹  

智驾扩展主要在 **输入侧（ego、多目标、地图）** 与 **评测侧（分层、跨域）**，核心骨架可迭代保留。

---

## 和 rgbt_uav_detection 的接口建议

建议先通过文件或 HTTP 对接，避免一开始就做强耦合代码依赖。

输入字段建议至少包括：

- `session_id`
- `frame_index`
- `frame_timestamp`
- `detections`
- `image_size`
- `model_version`

每个 detection 建议补：

- `track_id`
- `center`
- `bbox`
- `confidence`
- `class_name`

智驾扩展建议逐步增加：`ego_pose` 或等效、`lane/map` 引用 id、检测器版本与标定版本号（便于复现与回归）。

---

## 近期优先事项（维护视角）

1. **近期执行**以 **`docs/PLANNING.md` §8 执行规划** 为准（T1～T4 两周内、T5～T8 随后）。**训练排期**以 **§7（含 §7.1）** 为准：公开集已收敛时**不默认加训**；优先目标域 JSONL、跨域 `eval`、checkpoint 矩阵与跟踪/质量特征。  
2. 以 **`PLANNING.md` P0** 为能力基线：域对齐说明、回归评测命令固化；视频观感问题跟 **§7.1 / §8** 走管线而非跟 epoch。  
3. 新数据或新坐标系接入时，先更新 **`MODEL_SYSTEM_ARCHITECTURE.md`** 与相关 `convert_*` 文档再写代码。  
4. 公开集实验与自采数据路线分工保持与 **`MOTION_PREDICTOR_TRAINING_STAGES_ZH.md`** 一致，避免重复造轮子。

---

## 历史记录（原「截至 2026-04-15」条目归档）

早期里程碑（目录初始化、骨架、首轮训练入口等）已完成；当前进度以 **`PLANNING.md` §2 现状快照** 与 **`MODEL_SYSTEM_ARCHITECTURE.md`** 为准。原「下一步：真实样本、第一轮训练、对接可视化」已部分由 AV2/KITTI/MOT 链路与 `outputs/train_runs/`、`outputs/effect_videos/` 等产物覆盖，剩余差距见 **`PLANNING.md` §3**。
