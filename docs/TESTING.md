# 测试与演示

## 1. 当前可直接演示的内容

即使还没有真实训练结果，当前工程已经可以演示下面这些能力：

1. 把 `rgbt_uav_detection` 的输出标准化成 motion 项目自己的 frame JSONL
2. 从标准化结果中构建 `history/future` 运动样本
3. 用 tracker 分配 `track_id` 并计算速度
4. 在安装 `torch` 的环境中，跑第一版预测模型前向

## 2. 推荐演示方式

### 2.1 一键 smoke test

直接运行：

```bash
cd /home/liujuncheng/i_predictor_motion_prediction
python scripts/smoke_test_pipeline.py
```

这个脚本会自动生成：

1. 模拟 `latest_result` 输入
2. 模拟 `callback payload` 输入
3. 标准化 frame JSONL
4. motion samples
5. 一份测试总结 JSON

输出目录：

- `outputs/smoke_tests/`

## 3. 当前 smoke test 能证明什么

它能证明：

1. 新项目和旧项目的字段桥接已经打通
2. tracker、样本构建和数据结构不是停留在文档层
3. 当前工程已经能形成“可训练前的标准输入”
4. 如果环境安装了 `torch`，模型前向链路也能被直接验证

## 4. 当前 smoke test 不能证明什么

它还不能证明：

1. 真实训练效果
2. 真实预测精度
3. 在线视频演示效果
4. 比赛级方法优越性

## 5. 后续建议增加的测试

### 5.1 数据测试

1. 真实检测日志转样本测试
2. 样本字段完整性检查
3. 历史窗口长度与未来窗口长度检查

### 5.2 模型测试

1. 模型前向 shape 检查
2. loss 数值有效性检查
3. checkpoint 保存与加载检查

### 5.3 联调测试

1. 与 `rgbt_uav_detection` 的真实回调链路联调
2. 单段视频的完整离线预测演示
3. 可视化叠加历史轨迹和未来轨迹
