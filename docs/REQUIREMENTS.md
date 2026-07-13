# 需求定义

## 1. 项目名称

`基于时空特征融合演进算法的 i-predictor 运动预测系统`

## 2. 项目目标

本项目目标不是单纯做目标检测，也不是单纯做传统轨迹外推，而是构建一个具备以下能力的运动预测系统：

1. 接收来自上游多模态检测器的连续观测结果
2. 为目标分配稳定 `track_id` 并维护历史轨迹
3. 融合时间、空间和模态质量信息
4. 用演进式自适应机制动态调整融合策略
5. 输出未来若干时刻的运动轨迹与辅助解释信息
6. 在输入质量不足时输出可解释的 no-predict/low-confidence 状态

## 3. 任务范围

### 3.1 当前阶段纳入范围

1. 单目标条件预测
2. 以检测结果为输入的 tracking-by-detection
3. 基于历史窗口的未来轨迹预测
4. 基于局部 `RGB/T` patch 的空间特征建模
5. 基于置信度、亮度、热对比度、遮挡估计的质量建模
6. 输出未来轨迹点、未来速度与融合权重

### 3.2 当前阶段暂不纳入范围

1. 重新训练上游多模态检测器
2. 复杂多智能体交互图网络
3. 端到端联合检测与预测
4. 真正在线的模型自进化训练
5. 完整生产级部署

## 4. 上下游边界

### 上游：`rgbt_uav_detection`

负责：

1. `RGB-T` 图像输入
2. 帧级目标检测
3. 视频/流式会话
4. 结果回调或中间结果导出

### 本项目：`i_predictor_motion_prediction`

负责：

1. 检测结果标准化
2. 轨迹关联与历史状态维护
3. 运动样本构建
4. 时空融合演进预测
5. 预测指标、训练和 demo

## 5. 输入输出需求

### 5.1 第一版输入

每帧最少字段：

1. `session_id`
2. `frame_index`
3. `frame_timestamp`
4. `image_size`
5. `model_version`
6. `detections`

每个 detection 最少字段：

1. `bbox`
2. `confidence`
3. `class_id`
4. `class_name`

建议补充字段：

1. `rgb_brightness`
2. `thermal_contrast`
3. `occlusion_score`
4. `angle`

### 5.2 第一版输出

每个 track 至少输出：

1. `track_id`
2. `future_points`
3. `future_velocities`
4. `fusion_weights`
5. `uncertainty`
6. `coordinate_frame`
7. `prediction_status`
8. `quality_diagnostics`

`coordinate_frame` 必须显式标记为 `pixel`、`agent_centric` 或 `ground_plane`。没有相机标定时，系统不得把像素轨迹解释成真实世界米制轨迹。

`prediction_status` 至少覆盖：

1. `ok`
2. `history_too_short`
3. `track_too_young`
4. `large_bbox`
5. `velocity_jump`
6. `high_uncertainty`

## 6. 算法需求

第一版必须满足：

1. 不是单纯卡尔曼或常速度外推
2. 明确包含时序编码器
3. 明确包含空间特征编码器
4. 明确包含质量特征编码器
5. 明确包含演进式自适应门控
6. 明确包含输入质量诊断和低质量拒绝预测策略

## 7. 工程需求

当前阶段需要具备：

1. 独立项目目录
2. 标准化数据结构
3. 样本构建脚本
4. 训练脚本
5. demo 脚本
6. 基本评估指标
7. 项目级健康检查脚本
8. 可被上游检测系统调用的最小推理接口
9. 版本化 checkpoint 哈希、契约校验和显式 fallback
10. 多摄像头共享单模型运行时，每路 tracker/lifecycle 独立
11. 跨流故障隔离、容量限制、空闲回收和可复现资源门禁

## 8. 结果需求

短期结果要求：

1. 能构建运动预测样本
2. 能完成最小训练闭环
3. 能输出未来轨迹
4. 能解释融合权重

中长期结果要求：

1. 引入更强的空间语义
2. 引入更强的多目标交互
3. 提升预测稳定性与泛化能力
4. 形成可展示、可答辩、可对比的完整系统
5. 在固定机位或有标定场景下支持近似地面坐标输出
