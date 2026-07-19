# 上游接入样例

`upstream_queue_demo.py` 演示标准化 `FrameDetections` 进入单 worker 参考队列，再调用共享单模型的 `MultiStreamPredictionService`。参考队列强调可审计顺序与生命周期，不代表生产吞吐实现。

```powershell
py -3.11 examples/upstream_queue_demo.py `
  --frames datasets/motion_samples/public_video_v2_bytetrack/clips/mixkit_4401_crosswalk_crowd/frames.jsonl `
  --output outputs/release_demo/queue_predictions.jsonl `
  --stream-id camera-crosswalk `
  --max-frames 80
```

契约：

- `start()` 后才接纳更新；队列已满或开始关闭后拒绝新命令。
- update、reset、remove 在该参考 adapter 中按全局 FIFO 顺序执行。
- 异常通过 `Future` 原样暴露；上游可显式 reset 后重试同一帧，不能静默跳帧。
- `close()` 排空已接纳命令，调用底层 service 的排空关闭，并等待 worker 退出。
- 正式 profile 禁用 checkpoint fallback，并明确使用 `legacy_zero_context_v1`。
