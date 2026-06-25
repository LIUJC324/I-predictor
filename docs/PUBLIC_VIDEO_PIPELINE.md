# 公开视频伪标签与目标域微调

本流程用于在没有自采标注数据时，把许可明确的公开视频转换为像素域轨迹伪标签，并用于目标域微调或定性展示。

## Pipeline

```text
公开视频 mp4
  -> Ultralytics YOLO
  -> yolo_per_frame.jsonl
  -> frames.jsonl
  -> SimpleTrackManager
  -> motion_samples.jsonl
  -> train_motion_predictor.py
  -> target-domain checkpoint
```

主脚本：

- `scripts/public_video_to_motion_finetune.py`: 单段视频处理和可选微调。
- `scripts/build_mixkit_open_video_pack.py`: 批量构建当前 Mixkit 公开视频包。
- `scripts/build_public_video_pack.py`: 按 YAML 配置构建 `public_video_v2` 数据包。
- `scripts/merge_motion_samples_jsonl.py`: 合并多段 motion samples。

## Current Target-Domain Checkpoint

当前主展示 checkpoint：

- `outputs/train_runs/run_20260624_010107/best.pt`
- 配置：`configs/target_domain_finetune.yaml`
- 初始化权重：`outputs/train_runs/run_20260420_234823/best.pt`
- 数据域：公开视频像素平面伪标签

固定对比结果：

- target-domain FDE: `14.9319`
- constant-velocity FDE: `64.6539`

## Single Video Example

只生成伪标签和训练配置，不训练：

```powershell
python scripts/public_video_to_motion_finetune.py `
  --video path\to\clip.mp4 `
  --output-dir datasets/motion_samples/my_clip `
  --skip-train `
  --conf 0.35 `
  --min-bbox-area-ratio 0.00002 `
  --max-bbox-area-ratio 0.18 `
  --min-track-age 8 `
  --max-velocity-delta-norm 2500
```

使用默认 Mixkit 单段素材：

```powershell
python scripts/public_video_to_motion_finetune.py `
  --download-default `
  --output-dir datasets/motion_samples/public_mixkit_default `
  --skip-train
```

## Fixed Diagnostic Pack

当前展示和回归优先使用固定诊断集：

```powershell
python scripts/build_diagnostic_set.py --config configs/diagnostic_set.yaml
```

配置中固定了：

- 3 段公开视频
- YOLO 权重和置信度
- tracker 参数
- bbox 面积过滤
- 最小 track age
- 速度跳变保护
- 输出目录和命令记录

## Public Video V2 Pack

在无法自采数据的前提下，下一版目标域数据包使用 `configs/public_video_v2.yaml` 固定公开视频来源、用途和场景标签。

Dry-run 检查命令：

```powershell
python scripts/build_public_video_pack.py `
  --config configs/public_video_v2.yaml `
  --dry-run `
  --max-frames 12 `
  --device cpu
```

正式构建命令：

```powershell
python scripts/build_public_video_pack.py `
  --config configs/public_video_v2.yaml `
  --device cpu `
  --max-frames 450
```

按配置中的 `usage` 固定 session split：

```powershell
python scripts/split_motion_samples.py `
  --input datasets/motion_samples/public_video_v2/merged_motion_samples.jsonl `
  --output-dir datasets/motion_samples/public_video_v2/splits `
  --pack-config configs/public_video_v2.yaml
```

训练配置：

- `configs/target_domain_finetune_public_v2_session_split.yaml`

对比配置：

- `configs/baseline_comparison_public_v2.yaml`

分场景评估：

```powershell
python scripts/eval_scene_slices.py `
  --config configs/target_domain_finetune_public_v2_session_split.yaml `
  --checkpoint <checkpoint.pt> `
  --pack-config configs/public_video_v2.yaml `
  --device auto
```

当前 `public_video_v2` 配置 10 段 Mixkit 素材，其中 9 段进入 train/val/test，`mixkit_40917_junction_movement` 作为 `qualitative_only` 保留。数据包覆盖白天、夜间、雨天/低光、拥挤、行人过街、路口、近景大框等标签。每段视频必须保留 `source_page`、license 记录和 `diagnostics.json`。

## A/B Rendering

生成三路视频：

```powershell
python scripts/render_diagnostic_ab_videos.py --config configs/diagnostic_set.yaml
```

输出：

- `outputs/effect_videos/diagnostic_ab/*__diagnostic_ab.mp4`
- `outputs/effect_videos/diagnostic_ab/*__diagnostic_ab.diagnostics.json`
- `outputs/effect_videos/diagnostic_ab/diagnostic_ab_summary.json`

## Data And License Notes

- 默认 Mixkit 素材来源和说明写入每段输出目录的 `source_note.txt`。
- 公开视频伪标签不是人工真值，只能用于展示、相对回归和目标域适配实验。
- 若使用 BDD100K、JAAD、PIE、Cityscapes 等开放数据集，必须按各自 license 和引用要求处理。
- 不要把随机抓取的无授权视频作为可发表或可答辩的“真值”来源。

## Common Failure Modes

1. 近景车框过大：使用 `max_bbox_area_ratio` 过滤或在视频渲染时跳过预测线。
2. 短轨迹误触发：提高 `min_track_age`。
3. ID 抖动：降低拥挤片段权重，或引入 stronger tracker 做 A/B。
4. 时间尺度不一致：记录视频 FPS、`motion_dt`、history/future length。
5. 域混用：不要把 AV2 agent-centric checkpoint 直接用于像素视频展示。
