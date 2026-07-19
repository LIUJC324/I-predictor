# 上游接入契约

## 标准输入

上游检测器每帧提交一个 `FrameDetections`：

- `session_id`：一次连续有序会话。
- `frame_index`、`frame_timestamp`：同 session 内严格递增。
- `image_size`：`[width, height]`。
- `detections[]`：bbox、confidence、class ID/name 和可选质量字段。

缺少必需字段、非有限值或乱序帧会 fail closed。跨 session 默认 reset；处理异常后 pipeline 清空不确定状态，允许上游显式重试同一帧。

## 参考队列 adapter

```powershell
py -3.11 examples/upstream_queue_demo.py `
  --frames datasets/motion_samples/public_video_v2_bytetrack/clips/mixkit_4401_crosswalk_crowd/frames.jsonl `
  --output outputs/release_demo/queue_predictions.jsonl `
  --stream-id camera-crosswalk `
  --max-frames 80
```

`QueuedPredictionAdapter` 是单 worker、全局 FIFO 的参考实现：

1. `start()` 后才接纳命令。
2. `submit()` 返回 `Future`，异常不会被吞掉。
3. `reset_stream()` 与 `remove_stream()` 进入同一队列，因此相对 update 的顺序可审计。
4. transient failure 可由上游 reset 后重试同一帧；禁止静默跳过或自动改序。
5. `close()` 先停止接纳，再排空已接纳命令，关闭底层 service 并等待 worker 退出。

该 adapter 优先表达生命周期和正确性，不代表生产消息中间件、负载均衡或容量结论。

## 输出消费

下游必须先检查 `prediction_status`：只有 `ok` 才使用 `future_points`。`history_too_short`、`track_too_young`、`large_bbox`、`velocity_jump` 与 `high_uncertainty` 均是结构化 no-predict。

历史 checkpoint 的每条输出都会包含：

```json
{
  "feature_contract": "legacy_zero_context_v1",
  "spatial_context_status": "legacy_zero_unavailable",
  "recent_error_status": "legacy_zero_unavailable"
}
```

这表示模型结构存在空间与 recent-error 分支，但当前正式 checkpoint 没有真实在线输入闭环。

## 坐标

默认 `pixel`。固定接口样例：

```powershell
i-predictor-predict `
  --frames <frames.jsonl> `
  --checkpoint-profile bytetrack_public_v2 `
  --expected-checkpoint-id public_v2_bytetrack_20260710 `
  --no-allow-checkpoint-fallback `
  --coordinate-frame ground_plane `
  --homography-config configs/examples/homography_synthetic_demo.yaml `
  --output <predictions.jsonl>
```

样例矩阵仅用于验证配置、已知点和可逆性，不属于任何真实相机。实机必须替换为版本化机位标定，并重新验证已知点、视域边界和退化条件。
