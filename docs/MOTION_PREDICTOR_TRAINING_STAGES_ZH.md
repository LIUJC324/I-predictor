# 智驾场景人/车轨迹预测：主训、辅训、消融流程与数据说明

本文说明在本仓库（`scripts/train_motion_predictor.py` + `MotionPredictionDataset`）下，**主训 / 辅训 / 消融**各阶段的目标、数据与操作要求；并整理**公开数据集**的官方训练/测试划分（便于与论文或外部工具链对齐）。**当前无法自采数据时**，可仅用公开集按「辅训 + 主训（KITTI）+ 消融」路径完成实验。

---

## 1. 本仓库里「训练集 / 验证集」实际指什么

| 项目 | 说明 |
|------|------|
| **输入** | 单个 JSONL 文件路径，由配置项 `data.samples_path` 指定（例如 `datasets/motion_samples/kitti_train_samples.jsonl`）。 |
| **划分方式** | 由 `data.split_mode` 控制（见 `scripts/train_motion_predictor.py`）：<br>• **`by_session`（推荐，当前各 `configs/*.yaml` 默认）**：按 JSONL 行内的 `session_id`（缺省时用 `sample_id` 前缀）把**整条序列**划入训练或验证，`val_ratio` 作用在**序列个数**上（四舍五入），避免同一段轨迹泄漏到两侧。<br>• **`random`**：`random_split` 按**样本行**随机划分（旧行为）。 |
| **与「官方 val」的差异** | KITTI tracking 官方测试序列无公开真值；`by_session` 是在**训练域多序列**上的 hold-out，仍不等价于提交 KITTI test server，但比按行随机更接近常见论文做法。 |

实现位置：`scripts/train_motion_predictor.py`（`MotionPredictionDataset` + `Subset` / `random_split`）。训练开始时 `training.log` 首条 `run_started` 内含 `"split"` 字段；`resolved_config.json` 中 `data.split_detail` 记录具体划分（如验证集包含哪些 `session_id`）。

---

## 2. 公开数据：官方训练 / 测试（验证）划分（检索摘要）

以下链接为官方或常用说明页面，便于你下载数据、写转换脚本时对照。

### 2.1 KITTI Tracking（与本项目 KITTI 轨迹样本最接近）

- **官方页面**： [KITTI Object Tracking Evaluation (2D)](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)  
- **划分**：官方写明 *The object tracking benchmark consists of **21 training sequences** and **29 test sequences**.*（21 段训练序列 + 29 段测试序列。）  
- **验证**：测试集真值不向参赛者公开；非论文类/学生项目等，官方政策要求 **在训练集上自行划分** 做评估（同页 *Policy Update* 段落）。  
- **常见实践**：在 21 个训练序列上自行划分 train/val（例如 80%/20% 按帧或按序列），与检测任务中常见的「7481 训练图像拆 train/val」思路类似，但 **tracking 以序列为单位**，更合理的做法是 **按序列划分 val**，避免泄漏。

**与本仓库**：若 `kitti_train_samples.jsonl` 主要来自官方 **training** 标签，则当前 `val_ratio` 随机划分是「在训练域内的 hold-out」，**不等价**于 KITTI 29 个 test 序列上的在线评测。

### 2.2 MOTChallenge MOT17

- **官方数据页**： [MOT17 - MOT Challenge](https://motchallenge.net/data/MOT17/)  
- **划分**：提供 **train** 与 **test** 子集（测试集标注通常不公开，用于榜单提交）。  
- **学术验证常用做法**：在 **train** 上做 **half-train / half-val**（每个序列按时间切半，前半训练、后半验证），便于调参；工具链说明可参考 [MMTracking / MMDetection 数据集准备](https://mmdetection.readthedocs.io/en/dev-3.x/user_guides/tracking_dataset_prepare.html) 等文档中的 MOT17 目录约定。

**与本仓库**：`prepare_motion_samples_from_motchallenge.py` 默认使用 MOT 根目录下的 `train` 子集生成样本；若需与 half-val 一致，应在 **帧 / 序列级** 过滤后再生成 JSONL，而不是依赖脚本内随机 `val_ratio` 代替序列级划分。

### 2.3 Argoverse 2 Motion Forecasting（推荐作为「KITTI 之后」的公开主训替身）

- **主页**：[Argoverse 2](https://argoverse.org/av2.html)  
- **任务说明**：[Motion Forecasting - Argoverse User Guide](https://argoverse.github.io/user-guide/tasks/motion_forecasting.html)  
- **数据形态**：场景级 **Parquet**（与 [av2-api scenario_serialization](https://github.com/argoverse/av2-api/blob/main/src/av2/datasets/motion_forecasting/scenario_serialization.py) 表格格式一致）。

**与本仓库**：使用 `scripts/convert_av2_motion_forecasting_to_motion_jsonl.py` 将解压后的 `train/`（或含 `*.parquet` 的任意子目录）转为 `datasets/motion_samples/av2_train_samples.jsonl`，再用 `configs/av2_motion_predictor.yaml` 训练；`session_id` 对应 AV2 的 `scenario_id`，适合 `split_mode: by_session` 与 K-fold。

### 2.4 nuScenes（智驾多传感器，辅训/长期推荐）

- **预测任务说明**： [nuScenes prediction task](https://www.nuscenes.org/prediction)  
- **教程与划分 API**： [nuScenes prediction tutorial](https://www.nuscenes.org/tutorials/prediction_tutorial.html)  
- **常用接口**：`nuscenes-devkit` 中 `get_prediction_challenge_split("train"|"val", ...)` 返回预测挑战赛使用的 **train / val** 列表（以 agent 实例标识），便于与公开基线对比。

**与本仓库**：需额外脚本将 nuScenes 轨迹转为与本项目一致的 JSONL 行格式（字段需与 `MotionPredictionDataset` 一致），当前仓库未内置一键转换。

### 2.5 BDD100K / 其他驾驶场景数据

- **BDD100K** 等数据集通常提供官方 **train / val** 图像或视频列表；具体以 [BDD100K 官网](https://bdd100k.com/) 与对应子任务（检测、跟踪、MOT）文档为准。  
- 下载与格式随版本变化，接入时需自行核对标注格式并写到 JSONL。

---

## 3. 阶段一：主训（Primary）

**目标**：在 **与部署最接近的数据分布** 上学习主任务表征；智驾场景下应优先 **车载视角、人+车、真实道路**。

| 维度 | 要求 |
|------|------|
| **数据** | 首选 **自采或业务相关** 数据经检测/跟踪链生成的 JSONL（见 README 中 `prepare_motion_samples_from_yolo.py` 等）。**无法自采时**，可用 **KITTI tracking 训练域** 生成的 `kitti_train_samples.jsonl` 作为主训的 **公开集替身**（分布仍偏窄，仅作基线）。 |
| **配置** | `data.samples_path` 指向主训 JSONL；`train.lr`、`train.epochs`、`train.batch_size` 按资源调整；`seed` 固定便于复现。 |
| **验证** | 当前为 **同文件 `val_ratio` 随机验证**；若以后有自采数据，建议单独维护 `val.jsonl` 并在训练脚本侧支持双路径（需开发）或合并前手工切分。 |
| **命令示例（KITTI 替身主训；续训时加 resume）** | 在项目根目录：  
  `py -3 scripts/train_motion_predictor.py --config configs/kitti_compare_lr1e4.yaml`  
  若有上一轮 `best.pt`：`--resume-from outputs/train_runs/run_YYYYMMDD_HHMMSS/best.pt`。超参见 `configs/kitti_compare_lr1e4.yaml`。 |
| **产出** | `outputs/train_runs/run_YYYYMMDD_HHMMSS/` 下的 `training.log`、`training_summary.json`、`best.pt`、`last.pt`。 |

---

## 4. 阶段二：辅训（Auxiliary）

**目标**：用 **域相近、规模更大** 的数据做预训练或联合训练，提升泛化；**不替代**主训域的最终对齐。

| 维度 | 要求 |
|------|------|
| **数据** | 例如 **MOT17**（`mot17_train_samples.jsonl`）、未来可接 **nuScenes / BDD100K** 等，需转为相同 JSONL schema。 |
| **方式 A：两阶段** | 阶段 1 在大域上训练（如 `configs/mot17_stage1_pretrain.yaml`），阶段 2 在主训 JSONL 上小学习率微调（如 `configs/kitti_stage2_finetune.yaml`）。注意：从长周期 checkpoint 微调短 epoch 时，脚本会对「epoch 超出预算」做 **训练计划重置**（仍保留权重），见 `train_motion_predictor.py` 中相关逻辑。 |
| **方式 B：混合 JSONL** | 将多源样本合并为单一 JSONL（如 `kitti_mot17_aug_train_samples.jsonl`），用 `data.samples_path` 指向合并文件；**验证仍为随机比例划分**，与「按数据集分层 val」不一致，报告实验时需说明。 |
| **命令示例（MOT 预训练）** | `py -3 scripts/train_motion_predictor.py --config configs/mot17_stage1_pretrain.yaml` |

---

## 5. 阶段三：消融（Ablation）

**目标**：控制变量，判断 **是否要用辅域、学习率、速度损失权重** 等。

| 实验 | 变量 | 建议 |
|------|------|------|
| 基线 | 仅 KITTI JSONL，固定 `seed` 与 `val_ratio` | 与历史 `run_*` 对比 `best_fde`。 |
| +辅训 | 混合或 MOT→KITTI 两阶段 | 对比 **同一 `kitti_train_samples` 验证划分** 下的指标（需固定 `seed`；若改数据文件，仅相对比较）。 |
| 超参 | `lr`、`velocity_loss_weight` | 仓库内已有 `kitti_compare_lr1e4*.yaml` 等对比配置。 |

记录每次运行的 `run_dir`、`resolved_config.json` 与 `training_summary.json`，便于复现实验表格。

---

## 6. 无法自采时的「最小可行」训练路径（推荐顺序）

1. **主训（替身）**：`datasets/motion_samples/kitti_train_samples.jsonl` + `configs/kitti_compare_lr1e4.yaml`，从当前最佳 `best.pt` 续训或从随机初始化（需 yaml 中去掉 `resume_from` 且不使用 `--resume-from`）。  
2. **（可选）辅训**：MOT17 预训练后再 KITTI 微调；以 KITTI 上 `best_fde` 是否优于仅 KITTI 为准决定是否保留。  
3. **消融**：固定 seed，对比是否混合、不同 `lr` / `velocity_loss_weight`。

---

## 7. 数据文件与脚本索引（本仓库）

| 文件 / 脚本 | 作用 |
|-------------|------|
| `datasets/motion_samples/kitti_train_samples.jsonl` | KITTI 域运动样本（当前环境约 3.4 万+ 行）。 |
| `datasets/motion_samples/mot17_train_samples.jsonl` | MOT17 train 域样本。 |
| `datasets/motion_samples/kitti_mot17_aug_train_samples.jsonl` | KITTI + MOT 合并样本。 |
| `scripts/prepare_motion_samples_from_motchallenge.py` | MOT GT → 帧 JSONL → motion JSONL。 |
| `scripts/prepare_motion_samples_from_yolo.py` | YOLO 结果 → motion JSONL（自采数据就绪后使用）。 |
| `scripts/train_motion_predictor.py` | 训练入口；`--resume-from`、`--epochs`、`--device` 可覆盖配置。 |

---

## 8. 参考文献与链接汇总

1. KITTI Tracking 评估与数据划分说明：  
   https://www.cvlibs.net/datasets/kitti/eval_tracking.php  
2. KITTI 总览：  
   https://www.cvlibs.net/datasets/kitti/  
3. MOT17 数据：  
   https://motchallenge.net/data/MOT17/  
4. nuScenes 预测任务：  
   https://www.nuscenes.org/prediction  
5. nuScenes 预测教程（含 split API）：  
   https://www.nuscenes.org/tutorials/prediction_tutorial.html  

---

*文档版本：与仓库内 `train_motion_predictor.py` 及 `configs/*.yaml` 行为一致；若你后续增加「按序列划分 val」或双 JSONL 入口，请在本文件追加一节「数据划分 v2」。*
