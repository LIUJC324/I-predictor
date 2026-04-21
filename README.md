# I-predictor

基于时空特征融合演进算法的 `i-predictor` 运动预测系统。

当前仓库定位为独立于 `rgbt_uav_detection` 的新项目，负责把上游多模态检测结果转成：

1. 连续轨迹
2. 时空融合特征
3. 演进式自适应预测
4. 未来运动轨迹输出

## 当前状态

当前工程已经完成了第一阶段的基础闭环：

1. 独立项目目录与文档体系
2. 标准化数据结构
3. 轻量 tracking-by-detection 骨架
4. 时空融合演进预测器骨架
5. motion sample 构建脚本
6. 基础训练入口、评估指标和 demo 脚本
7. 与 `rgbt_uav_detection` 的结果转换与样本准备脚本
8. 可直接运行的 smoke test

当前还没有真实训练结果，但已经具备从上游结果走到 motion sample 的完整工程链路。

## 项目目标

本项目目标不是单纯做检测，也不是只做传统卡尔曼外推，而是构建一个具备以下能力的运动预测系统：

1. 接收多模态检测器的连续观测结果
2. 为目标分配稳定 `track_id` 并维护历史状态
3. 融合时间、空间和模态质量信息
4. 通过演进门控动态调整预测策略
5. 输出未来若干时刻的轨迹、速度与不确定度

## 仓库结构

```text
I-predictor/
├── configs/
├── docs/
├── scripts/
├── src/
│   ├── data/
│   ├── prediction/
│   ├── serving/
│   └── tracking/
└── outputs/
```

## 已实现模块

### 数据与接口

- `src/data/structures.py`
- `scripts/convert_rgbt_results_to_motion_jsonl.py`
- `scripts/convert_yolo_results_to_motion_jsonl.py`
- `scripts/prepare_motion_samples_from_rgbt.py`
- `scripts/prepare_motion_samples_from_yolo.py`
- `scripts/build_motion_prediction_dataset.py`

### 跟踪与预测

- `src/tracking/tracker.py`
- `src/prediction/models/`（**TransformerFusionPredictor** + `fusion_components.py`，`build_motion_predictor`）
- `src/prediction/dataset.py`
- `src/prediction/metrics.py`

### 训练与演示

智驾场景下主训 / 辅训 / 消融流程与公开数据 train–val 说明见：`docs/MOTION_PREDICTOR_TRAINING_STAGES_ZH.md`。训练默认使用配置项 `data.split_mode: by_session`，按 `session_id` 划分 train/val，避免同序列泄漏到验证集。公开主训推荐 **Argoverse 2 Motion Forecasting**：`scripts/convert_av2_motion_forecasting_to_motion_jsonl.py` → `configs/av2_motion_predictor.yaml`。

- `scripts/train_motion_predictor.py`
- `scripts/demo_motion_predictor.py`
- `scripts/smoke_test_pipeline.py`

## 与 `rgbt_uav_detection` 的关系

推荐分工是：

1. `rgbt_uav_detection`
   - 负责 `RGB-T` 检测
   - 负责视频/流式输入
   - 负责输出检测结果
2. `I-predictor`
   - 负责轨迹关联
   - 负责时空特征融合
   - 负责演进式预测
   - 负责未来轨迹输出

也就是说，前者是 `observer`，后者是 `predictor`。

## 快速开始

### 1. 运行 smoke test

```bash
cd /home/liujuncheng/i_predictor_motion_prediction
python scripts/smoke_test_pipeline.py
```

运行后会在 `outputs/smoke_tests/` 生成：

1. 标准化 frame JSONL
2. motion sample JSONL
3. smoke test 总结文件

### 2. 从上游结果生成 motion samples

```bash
python scripts/prepare_motion_samples_from_rgbt.py \
  --input path/to/rgbt_results.jsonl \
  --frames-output outputs/frames.jsonl \
  --samples-output outputs/motion_samples.jsonl \
  --history 8 \
  --future 5
```

### 2.1 从 YOLO 结果生成标准 frame JSONL

可先使用示例映射文件 `configs/yolo_field_mapping.example.json`，按你的 YOLO 输出字段做修改：

```bash
python scripts/convert_yolo_results_to_motion_jsonl.py \
  --input path/to/yolo_outputs.jsonl \
  --output outputs/yolo_frames.jsonl \
  --mapping-config configs/yolo_field_mapping.example.json \
  --default-fps 10 \
  --default-width 1280 \
  --default-height 720
```

### 2.2 YOLO 一步生成 motion samples

```bash
python scripts/prepare_motion_samples_from_yolo.py \
  --input path/to/yolo_outputs.jsonl \
  --frames-output outputs/yolo_frames.jsonl \
  --samples-output outputs/yolo_motion_samples.jsonl \
  --mapping-config configs/yolo_field_mapping.example.json \
  --history 8 \
  --future 5
```

### 3. 训练第一版预测器

```bash
python scripts/train_motion_predictor.py \
  --config configs/default_motion_predictor.yaml
```

训练过程中会在 run 目录下自动生成：

1. `training.log`（纯文本/JSON 行日志）
2. `metrics.jsonl`
3. `metrics.csv`
4. `tensorboard/`（可直接可视化）

使用 TensorBoard 可视化：

```bash
tensorboard --logdir outputs/train_runs
```

继续训练（断点续训）示例：

```bash
python scripts/train_motion_predictor.py \
  --config configs/kitti_motion_predictor.yaml \
  --resume-from outputs/train_runs/run_xxx/best.pt \
  --epochs 80
```

GPU 加速示例：

```bash
python scripts/train_motion_predictor.py \
  --config configs/kitti_motion_predictor.yaml \
  --device cuda:0
```

## 当前可展示成果

当前最适合展示的不是最终指标，而是工程闭环：

1. `rgbt_uav_detection` 输出可转换为标准 frame JSONL
2. 标准 frame JSONL 可转为 motion samples
3. tracker 可生成 `track_id`、速度和历史状态
4. 预测器骨架已具备时序、空间、质量和演进门控 4 类模块
5. smoke test 可直接演示当前工程量与阶段成果

## 文档

建议按下面顺序阅读：

1. [需求定义](docs/REQUIREMENTS.md)
2. [当前状态](docs/STATUS.md)
3. [路线图](docs/ROADMAP.md)
4. [规划](docs/PLANNING.md)
5. [基本原理](docs/BASIC_PRINCIPLES.md)
6. [测试与演示](docs/TESTING.md)

## 近期规划

### 短期

1. 用真实检测结果生成第一批样本
2. 跑第一轮真实训练
3. 完成第一轮实验记录与可视化
4. 把真实空间 patch 接入训练链

### 中期

1. 强化空间上下文
2. 强化质量特征
3. 完成基础 ablation
4. 提升跟踪稳定性

### 长期

1. 引入多目标交互
2. 引入更强空间语义
3. 强化演进式自适应策略
4. 形成完整比赛演示与材料
