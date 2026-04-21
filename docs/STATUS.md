# 当前状态

## 已完成

1. 新项目已独立到 `/home/liujuncheng/i_predictor_motion_prediction`
2. 已明确与 `rgbt_uav_detection` 的上下游关系
3. 已补第一版核心骨架：
   - `src/data/structures.py`
   - `src/tracking/tracker.py`
   - `src/prediction/models/transformer_fusion_predictor.py`、`fusion_components.py`
   - `scripts/build_motion_prediction_dataset.py`
4. 已补最小训练链：
   - `src/prediction/dataset.py`
   - `src/prediction/metrics.py`
   - `scripts/train_motion_predictor.py`
   - `scripts/demo_motion_predictor.py`
   - `configs/default_motion_predictor.yaml`
5. 已补对接脚本：
   - `scripts/convert_rgbt_results_to_motion_jsonl.py`
   - `scripts/prepare_motion_samples_from_rgbt.py`
6. 已完成最小自检：
   - Python 语法检查通过
   - 样本构建脚本可运行
   - 伪造检测流可生成 `history/future` 样本
7. 已补可展示成果的 smoke test：
   - `scripts/smoke_test_pipeline.py`
   - `docs/TESTING.md`

## 当前能复现什么

### 上游

- `rgbt_uav_detection` 的检测输出链路
- 现有视频/流式检测服务

### 本项目

- 基于帧级检测结果构建轨迹样本
- 为每个目标分配 `track_id`
- 维护历史状态窗口
- 构造第一版时空融合演进预测模型
- 把 `rgbt_uav_detection` 的结果转成标准 frame JSONL
- 一步把上游结果整理成 motion samples
- 使用默认配置启动训练入口
- 对单个样本执行最小推理 demo
- 运行一键 smoke test 展示标准化、tracking、样本构建和可选模型前向

## 当前还不能说已经完成的部分

1. 还没有真实训练结果
2. 还没有真实数据集样本产物
3. 还没有在线视频 demo
4. 还没有与旧项目做正式接口对接
5. 还没有完成比赛材料和消融实验

## 当前目标

短期目标是把“可讨论的方案”变成“可训练、可对接、可展示的最小系统”：

`frame detections -> tracking -> motion samples -> TransformerFusionPredictor`

## 接下来最优先

1. 用真实检测结果生成第一批样本
2. 跑第一轮真实训练
3. 做第一轮实验记录和可视化
4. 把空间 patch 真正接入
