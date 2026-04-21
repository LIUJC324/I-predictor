# 规划：智驾场景下人、车轨迹预测

本文在**当前仓库已落地能力**之上，规划要达到「智能驾驶相关场景中人、车未来轨迹可用预测」还需完成的工作。**若要直接按周执行，请跳到 §8 执行规划。** 与阶段化训练/数据说明交叉引用：`docs/MOTION_PREDICTOR_TRAINING_STAGES_ZH.md`；系统落地结构见：`docs/MODEL_SYSTEM_ARCHITECTURE.md`。

---

## 1. 目标定义（智驾语境）

在下列约束下，系统应能**稳定、可评测、可对接下游**地输出多目标未来轨迹：

| 维度 | 建议目标（可随项目资源裁剪） |
|------|------------------------------|
| **对象类别** | 至少覆盖行人、骑行者、乘用车、货车/巴士等高频交通参与者；与检测/跟踪类别对齐。 |
| **时间尺度** | 与规划/控制衔接：例如 **1.5～6 s** 未来窗口；`motion_dt` 与传感器频率或跟踪步长一致（当前训练常见 0.1 s，需与车载 10–30 Hz 对齐或重采样）。 |
| **坐标系** | 明确一种**部署坐标系**：自车坐标 / 图像像素 / 地面米制（需标定或 HD map）；训练、评测、在线推理三者一致或有可文档化的变换链。 |
| **输出形态** | 单模态或多模态轨迹、不确定度、（可选）交互解释；满足规划模块对缺失/遮挡的降级策略。 |
| **运行形态** | 离线评测闭环已具备；在线需延迟预算、丢帧与 ID 切换策略。 |

当前仓库默认是**单目标条件预测**（每条样本一个 agent 的 history→future），与「全场景多目标同时预测」之间仍有产品级差距，见下文第 3 节。

---

## 2. 现状快照（截至文档更新时）

下列为仓库内**已可复现**的主干能力，作为规划起点：

1. **数据与转换**：KITTI tracking、MOTChallenge、YOLO/检测结果、Argoverse 2 Motion Forecasting 等 → 统一 motion JSONL；`MotionPredictionDataset` 支持 `agent_centric`、按 `session_id` 的 `by_session` 划分等。
2. **模型与训练**：**`TransformerFusionPredictor`**（`build_motion_predictor`）+ `train_motion_predictor.py`；指标含 ADE/FDE、速度项等；多份 `configs/*.yaml` 与 `outputs/train_runs/` 实验目录。旧 GRU 版已移除，历史 `best.pt` 需重新训练。
3. **推理与展示**：`demo_motion_predictor.py`（单样本）；`generate_model_effect_video.py`（实拍/网络视频 + YOLO + 跟踪 + 叠画）；`eval_motion_predictor.py`（离线评估入口，以仓库为准）。
4. **跟踪**：`SimpleTrackManager` 轻量 tracking-by-detection，适合原型，**不等价**于生产级多目标跟踪器。

与智驾场景的**主要缺口**：公开集（如 AV2）与**车载相机像素域**分布不一致；缺**自车运动补偿与标定**链；缺**多目标交互与场景级上下文**；跟踪与检测抖动对预测的影响未系统治理；缺少与业务数据一致的**闭环指标与回归集**。

---

## 3. 差距分析（要做什么）

### 3.1 数据与域

- **业务相关数据**：在可合规前提下，积累自车视角、人+车共现、多天气/光照的检测+跟踪+（若有）定位真值或弱标定轨迹，并固化为与现有 JSONL 同构的样本管线。
- **无自采实拍时的替代路径（当前约束）**：若无法取得自有车载视频，仍可用 **（1）开源驾驶数据集**、**（2）平台明确允许再利用的公开视频** 构造「近部署」训练信号。做法是：下载片段 → 用本仓库 **YOLO + `SimpleTrackManager` 同类逻辑**（或 `prepare_motion_samples_from_yolo.py` 管线）生成 **伪真值轨迹 JSONL** → 再 **有监督微调**（从 KITTI 或 AV2 权重 init）。可选数据来源示例（均需自行核对许可与引用要求）：**nuScenes / Waymo Open Motion / BDD100K** 等带标注或易转轨迹的开放集；**MOTChallenge、KITTI** 已在本仓库；**Mixkit、Pexels、Pixabay** 等素材站仅作**无标弱监督/定性叠画**时需遵守各站 License，且轨迹标签来自检测链而非人工真值。**不要**把无授权爬取的随机视频当作可发表结果的真值来源。
- **公开集角色**：AV2 等适合学**运动先验与 agent-centric 表示**；KITTI/MOT 等贴近**图像平面轨迹**，适合作为向车载像素域过渡的桥；需在文档与实验中明确「主训/辅训/微调」分工（见 `MOTION_PREDICTOR_TRAINING_STAGES_ZH.md`）。
- **坐标与标定**：无自车标定时，公开视频上仍以 **像素平面 + 检测链速度** 为主；若使用开放数据集的 **camera pose / map**，可在转换脚本中逐步接入，与 `agent_centric` 训练路径对齐。**AV2 权重 + 纯网络视频** 叠画时仍需理解尺度为启发式，见 `CHECKPOINT_MATRIX.md`。

### 3.2 表示与任务形式

- **历史长度与 horizon**：与智驾规划一致地固定 `history_len` / `future_steps`，并在数据转换、训练、推理三端统一；避免默认短历史与长规划需求不匹配。
- **多类别**：数据层按 `class_name` 分层统计与分层采样；模型侧可选类别嵌入或分头，避免「车」主导损失。
- **从单目标样本到多目标在线**：在线需对**每个活跃 track** 调预测器；需定义**邻居上下文**（见下）是否作为输入，否则仍是独立条件预测。

### 3.3 跟踪与观测质量

- 升级或可选接入 **更强 MOT**（含深度 SORT/ByteTrack 类或业务侧跟踪服务），并定义 **track 生命周期**（新建、合并、拆分）与预测缓存的联动。
- 补全 **质量特征** 的真实来源（遮挡、检测分、轨迹长度、跳变惩罚），与 `REQUIREMENTS.md` 对齐，减少「占位零向量」比例。

### 3.4 模型与场景理解

- **空间分支**：从「bbox 裁 patch」扩展到可选 **BEV 栅格 / 车道线 raster / 局部语义**，需新数据接口与配置开关。
- **交互与场景**：邻近 agent 相对位姿、速度、车道关系；实现上可从「局部图 + 聚合」到「简化 social pooling」分阶段引入，避免一步上大图 Transformer。
- **不确定度与多假设**：规划与安全常需多模态或分位数；当前有 uncertainty 头，需与**标定后位移误差**联合评测，定义是否满足下游阈值。

### 3.5 评测与回归

- 固定 **session 级验证集** + 与智驾相关的 **分层指标**（横穿、转弯、拥堵、夜间等子集，依赖元数据标注）。
- **跨域评测**：AV2 训 → KITTI/MOT/**公开视频伪标签 JSONL** 小段，量化 domain gap；无真值时以 **检测一致性 + 时序平滑** 或开放子集上的代理指标为主。
- **延迟与吞吐**：单帧多目标推理耗时、CPU/GPU 预算，写入验收标准。

### 3.6 工程与产品化

- **配置与 checkpoint 治理**：训练域（`checkpoint["config"]["data"]`）与推理脚本默认行为一致，避免混用 AV2 与 KITTI 权重导致可视化误解。
- **服务接口**：`src/serving/` 若已有雏形，需与稳定输入 schema、版本化模型 manifest 对齐。
- **安全与冗余**：预测仅作辅助；异常输出检测、回退到运动学外推等策略属产品层，但研发阶段应预留钩子。

---

## 4. 分阶段工作包（建议优先级）

### P0：可验收的「车载像素域」基线（约 4～8 周，可并行）

1. 固定一条 **KITTI 或 MOT + YOLO 自生成 JSONL** 为主训/微调主数据，使 `generate_model_effect_video.py` 与 `ADE/FDE` 在同一域内可对照。
2. 文档化并脚本化 **checkpoint 选择矩阵**（数据域 × `agent_centric` × horizon）。
3. 补齐 **回归评测脚本** 调用链（固定 seed、固定 val sessions），每次改模型或数据可对比。
4. 质量特征：至少接入 **检测置信度 + 轨迹长度 + 简单遮挡 proxy** 中的两项实值。

### P1：向真实智驾数据靠拢（约 2～4 月）

1. **目标域数据接入（无自采时 = 开放集 + 公开视频）**：与 `prepare_motion_samples_from_yolo.py` 同构：对 **nuScenes 等可脚本化下载的序列** 或 **已获授权的公开行车片段** 跑检测—跟踪—样本构建；若未来有合作方再补 **ego pose** 字段约定。
2. **自车运动补偿**：历史/future 在 ego 或地面系对齐；与现有 `agent_centric` 数据路径统一设计，避免两套数学定义。
3. **多目标上下文 v0**：例如每条样本拼接 K 个近邻的相对状态摘要向量，或 crop 扩大视野，做 ablation。
4. 更强跟踪器可选插件化，对比 ID switch 对 FDE 的影响。

### P2：场景级与产品级（中长期）

1. BEV/地图弱约束、可行驶区域 mask（若数据允许）。
2. 多模态轨迹或轨迹 + 意图联合；与规划栈对接的 API 与版本发布流程。
3. 持续学习/周期性重训不在本期必达，但数据与配置需支持**可重复训练管线**。

---

## 5. 与仓库脚本的映射（执行清单）

| 工作包 | 主要涉及 |
|--------|----------|
| JSONL 与划分 | `scripts/*convert*`, `scripts/prepare_motion_samples_*.py`, `configs/*.yaml`, `train_motion_predictor.py` |
| 训练与指标 | `scripts/train_motion_predictor.py`, `src/prediction/metrics.py` |
| 离线评测 | `scripts/eval_motion_predictor.py` |
| 实拍/视频定性 | `scripts/generate_model_effect_video.py`（需与 checkpoint 域一致） |
| 公开视频伪标签 + 微调 | `scripts/public_video_to_motion_finetune.py`（见 **`docs/PUBLIC_VIDEO_PIPELINE.md`**） |
| 多源 Mixkit 合并训练包 | `scripts/build_mixkit_open_video_pack.py`、`scripts/merge_motion_samples_jsonl.py`；数据集清单见 **`docs/OPEN_VIDEO_DATASETS.md`** |
| 架构与接口 | `docs/MODEL_SYSTEM_ARCHITECTURE.md`, `src/data/structures.py`, `src/tracking/tracker.py` |

---

## 6. 风险与依赖

- **无自车标定与无业务数据**时，公开视频叠画仅能作**定性**展示，不宜作为智驾安全验收指标；使用网络视频须保留 **来源、许可、版本** 记录。
- **检测/跟踪错误**会污染标签与在线输入；需同步定义「上游误差下界」与数据清洗规则。
- **算力与数据合规**可能限制 AV2 全量与长 horizon 实验，需在 `configs` 中保留可缩小规模的 smoke 配置。

---

## 7. 下一步训练路线（推荐执行顺序）

### 7.1 审查结论（是否还要继续训）

结合 **此前 AV2 / KITTI 实验结论**（当时 `training_summary.json` 已随 `outputs/train_runs/` 清理删除；数值备忘见 `docs/EVALS_REGRESSION_SNAPSHOT.md`）与你在 KITTI/MOT 上的既有判断：

- **AV2**：在旧 v1 模型上验证集曾达 **best FDE ≈ 4.23 m**、**ADE ≈ 1.59 m** 量级，相对常速基线有优势；末段属收敛平台区，**再堆同分布训练轮次对指标提升边际很小**（v2 需重训后再对同一结论做验证）。
- **KITTI/MOT**：你判断已**趋于拟合验证指标**且**实拍叠画仍不佳**——更符合 **部署链路与训练分布脱节**（YOLO+轻量跟踪的像素观测、时间步、噪声；AV2 米制 agent-centric 与未标定视频的尺度/语义差等）。

**结论**：在**不更换数据形态、不增加「近目标域」微调数据**（自采 **或** 公开视频/开放集经 YOLO 轨迹 JSONL）的前提下，**没有必要把「继续 KITTI/MOT/AV2 同类训练」当作改善叠画观感的主手段**；资源更应投向 **§4 P1**（在许可范围内扩充 **开放集 + 伪标签轨迹**、跟踪与输入质量、可选域自适应），而非重复刷同一公开划分。

以下路线表保留为**可选实验**；默认优先级以 **§7.1** 为准，已整体下调「再训公开集」的紧迫性。

| 顺序 | 路线 | 目的 | 建议动作 |
|------|------|------|----------|
| **1** | **KITTI 像素域微调（第二轮）** | 仅在仍希望**压缩 KITTI hold-out 上最后一点 FDE** 时尝试；**不应对实拍观感抱高期望**。 | `configs/kitti_p0_planning_baseline_round2.yaml`；若有 v2 第一轮权重则 `--resume-from <best.pt> --reinit-schedule`；训后 `eval_motion_predictor.py` + 实拍定性。 |
| **2** | **MOT17 辅训或 KITTI+MOT 混合** | 丰富类别与拥挤场景下的轨迹分布；**若 KITTI/MOT 已饱和，收益有限**。 | `prepare_motion_samples_from_motchallenge.py` + 新 `configs/*.yaml`；按需启动，非默认必做。 |
| **3** | **AV2 主训或续训** | 旧 v1 上 AV2 验证指标曾达较好水平；**v2 需重训后再评估**。续训仅在有**新数据划分、更长 horizon、或结构再改动**时再开。 | 优先做 **AV2→KITTI/实拍域** 的 `eval` 与误差分析，而非盲目加 epoch。 |
| **4** | **跨域回归表** | 固化「哪颗权重在什么验证集上多少 ADE/FDE」，避免混用 checkpoint。 | 对每颗常用 `best.pt` 固定跑 `eval_motion_predictor.py`（**各自匹配的配置与数据域**），结果记入实验笔记与 **`docs/CHECKPOINT_MATRIX.md`**。 |
| **5** | **Horizon / history 对齐** | 仅当产品定义了与当前 5 步/0.1s **不同的规划窗口**时再单开分支训练。 | 数据与 `model.future_steps`、`motion_dt` 三端一致后训；属需求驱动，非日常默认。 |

**近期默认优先级（修订）**：**冻结**「为改视频而继续刷 KITTI/MOT/AV2 同配置训练」；优先 **P1 数据与管线** 与 **上表路线 4**；若业务明确要再榨 KITTI 指标，再考虑路线 1。

---

## 8. 执行规划（按周落地，推荐阅读）

本节把 §4 P0/P1、§7.1 结论与工程现实收成**一条时间轴**：先治理与度量，再动数据与管线，最后才考虑结构级模型改动或新训练。

### 8.1 总策略（一句话）

**公开集权重已够用指标时，停止为「救视频」加训；把人力放在「与视频同分布的输入 + 坐标/时间一致 + 可回归的评测」上。**

### 8.2 第 1～2 周：治理与基线表（几乎不写模型代码）

| 序号 | 任务 | 产出 / 验收 |
|------|------|-------------|
| T1 | **Checkpoint 矩阵**：为每颗常用 `best.pt` 写清一行：`数据域`、`agent_centric`、`future_steps`、`motion_dt`、推荐用途（AV2 离线 / KITTI 像素实拍 / 勿混用）。 | **`docs/CHECKPOINT_MATRIX.md`**（已建）；`generate_model_effect_video` 与矩阵一致选用权重。 |
| T2 | **固定 eval 回归**：对「KITTI 口径」「AV2 口径」各选一颗常用 `best.pt` 跑 `eval_motion_predictor.py`，命令与结果数值存档。 | **`docs/EVALS_REGRESSION_SNAPSHOT.md`** + `configs/regression/*.yaml`；checkpoint 路径随新训练更新。 |
| T3 | **实拍定性协议**：固定 1～2 段测试视频 + 固定 YOLO 权重 + 固定 `--history-size` / `agent_centric_local_scale`；只改 checkpoint 做 A/B。 | 协议已写入 **`docs/CHECKPOINT_MATRIX.md`** §实拍 A/B；每次发版附输出路径与命令行。 |
| T4 | **停掉无效 GPU 占用**：无目标域改动的 KITTI round2 等训练任务默认不排期。 | 团队内约定；需要时单开任务单。 |

### 8.3 第 3～8 周：视频链路 / 目标域数据（优先于再训）

| 序号 | 任务 | 产出 / 验收 |
|------|------|-------------|
| T5 | **近目标域 JSONL（无自采时）**：在 **许可明确的公开视频** 或 **开放数据集序列** 上，用 `prepare_motion_samples_from_yolo.py`（先 YOLO 导出再转 JSONL）或 MOT/KITTI 已有链生成 **伪标签轨迹**；按 `session_id` 留出部分序列做 val。 | **已实现**：`scripts/public_video_to_motion_finetune.py` + **`docs/PUBLIC_VIDEO_PIPELINE.md`**；默认 Mixkit 源；加长 `--max-frames` 或多段合并以增大样本量。 |
| T6 | **有监督微调（可选、短程）**：从 `173002`（像素域叠画优先）或 `000413`（需与 agent-centric 后处理一致）init，**只在 T5 JSONL** 上小 lr、少 epoch；val 为同分布 hold-out session；叠画用 **与训练同一来源** 的公开片段做 A/B。 | 新 `configs/*.yaml` + 一次 `train_runs`；离线 val 与叠画定性同向变好才算成功。 |
| T7 | **跟踪与观测**：评估是否替换/并行 `SimpleTrackManager`（如 ByteTrack 等）或调参；记录 ID switch 频率与预测失败样例。 | 简短对比笔记；与 T3 协议结合。 |
| T8 | **质量特征落地（P0-4）**：至少 **检测置信度 + 轨迹长度** 进入 `quality` 向量（若尚未实值化）。 | Dataset/encoder 路径可测；可做有无 ablation。 |

### 8.4 第 2～4 月：智驾向 P1 加深

| 序号 | 任务 | 产出 / 验收 |
|------|------|-------------|
| T9 | **自车 / 时间戳**：样本与接口中约定 `ego_pose` 或等效；历史–未来与自车或地面系对齐方案（文档 + 原型）。 | 设计评审通过后再动大规模标注。 |
| T10 | **多目标上下文 v0**：邻域状态摘要或扩大 crop；ablation 表一张。 | 离线指标或实拍主观之一有增益即可进入下一迭代。 |
| T11 | **跨域与延迟**：AV2 权重在 KITTI val 上 eval 一次量化 gap；多目标单帧推理耗时粗测。 | 数字写入规划附录或实验笔记。 |

### 8.5 不做清单（避免空转）

- 不为「视频还差」在无新数据、无管线改动时继续 **同配置加长 KITTI/MOT/AV2 训练**。  
- 不把 **未标定实拍观感** 当作唯一验收标准。  
- 不在未写清 **坐标系与 dt** 的情况下开长 horizon 分支。

### 8.6 若必须再训（触发条件）

仅当满足以下**至少一条**时再排训练：目标域 JSONL 就绪；`future_steps` / `history` / `motion_dt` 变更；模型结构改动；或公开集**重新划分/换新子集**需重训基线。

---

## 9. 文档维护

- 本文件随里程碑更新 **§2 现状**、**§4 阶段**、**§7 训练路线**与 **§8 执行规划**的完成勾选。
- 路线图级条目与阶段命名以 `docs/ROADMAP.md` 为准，二者保持交叉引用。
