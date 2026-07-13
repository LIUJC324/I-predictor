# 配置索引

当前配置只保留正在使用的训练、数据版本、回归和 serving 工作流；历史实验不应混入正式 profile。

## 核心配置

- `checkpoint_registry.yaml`：版本化 checkpoint 哈希、模型/数据契约、生命周期、tracker 兼容性、不确定度默认值和 fallback profile。
- `default_motion_predictor.yaml`：最小默认训练配置。
- `kitti_motion_predictor.yaml`：KITTI 像素域训练配置。
- `target_domain_finetune.yaml`：历史公开视频目标域微调配置。
- `target_domain_finetune_session_split.yaml`：显式 session 级 train/val/test 的目标域配置。
- `target_domain_finetune_public_v2_session_split.yaml`：public-video v2 session split 微调配置。

## 诊断与回归

- `diagnostic_set.yaml`：固定公开视频诊断片段、过滤器、checkpoint 和输出路径。
- `baseline_comparison.yaml`：模型与常速度 baseline 的固定比较。
- `public_video_v2.yaml`：包含来源、用途和场景标签的 Mixkit public-video v2 数据包配置。
- `public_video_v2_bytetrack.yaml`：从冻结 v2 frames 用类别隔离 ByteTrack 重建历史样本的数据版本 recipe；该版本早于实例级 ID 契约，不是 idsafe 版本。
- `target_domain_finetune_public_v2_bytetrack_session_split.yaml`：版本化 ByteTrack split 的短轮微调配置。
- `baseline_comparison_public_v2_bytetrack.yaml`：KITTI、历史目标域和 ByteTrack 微调权重对比。
- `serving_regression_public_v2_bytetrack.yaml`：通过正式 ByteTrack profile 解析的拥挤、低光和白天 serving 门禁，并要求 ByteTrack backend 与实例级 ID 质量标志均为 `1.0`。
- `stream_stability_public_v2_bytetrack.yaml`：重复 session 的 RSS、GPU、吞吐、reset、活跃轨迹和 checkpoint 身份门禁。
- `multistream_stability_public_v2_bytetrack.yaml`：三路摄像头共享单模型的并发、逐流完整性、资源和故障隔离门禁。
- `baseline_comparison_public_v2.yaml`：public-video v2 验证集比较模板。
- `regression/kitti_eval_run_20260416_173002.yaml`：KITTI checkpoint 回归配置。

运行 `scripts/run_tracker_ab.py --config configs/diagnostic_set.yaml` 做 tracker A/B。`simple_iou` 保留为历史 baseline；类别隔离 `byte_track` 已通过 public-v2 固定门禁，新实验应派生独立数据版本，不能覆盖旧包元数据。

## 示例

- `yolo_field_mapping.example.json`：任意 YOLO JSON/JSONL 输出的字段映射示例。

历史 AV2、MOT17 和多轮 KITTI 消融配置已移除，避免过期实验干扰当前完整训练、评估与 serving 主线。

## idsafe-v2 原子派生数据包

- `public_video_v2_bytetrack_idsafe_v2.yaml`：从冻结的 `public_video_v2` frames 派生实例级 ID 安全的 ByteTrack schema-v2 数据包。该 recipe 固定 tracker 合同与历史 lifecycle 参数，默认构建只允许原子发布一次；`--dry-run` 只读预检，`--verify-existing` 只读复核已发布对象的 canonical bytes、逻辑路径、SHA-256、大小、行数与 schema。
- 历史 `public_video_v2.yaml` 与 `public_video_v2_bytetrack.yaml` 仍是只读基线，不得被 idsafe-v2 构建覆盖或原地更新。
