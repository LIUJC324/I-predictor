# 预测效果诊断与展示评估

更新时间：2026-06-24

本文档说明当前“预测效果不好”如何拆成可复现、可定位的问题。近期默认不重写 `TransformerFusionPredictor` 主干，优先检查数据域、坐标尺度、时间尺度、tracker 抖动、baseline 对照和视频叠画。

## 1. 固定诊断集

配置文件：

- `configs/diagnostic_set.yaml`

默认包含 3 段公开视频：

- `day_highway`: 白天道路，主要是车辆。
- `night_traffic`: 夜间雨天道路，低光和反光明显。
- `crowded_intersection`: 拥挤人车混行场景。

构建命令：

```powershell
python scripts/build_diagnostic_set.py --config configs/diagnostic_set.yaml
```

输出：

- `outputs/diagnostics/public_video_v1/diagnostic_manifest.json`
- 每段视频的 `frames.jsonl`
- 每段视频的 `motion_samples.jsonl`
- 每段视频的 `source_note.txt`

manifest 记录帧数、样本数、FPS、`motion_dt`、类别分布、track 数、短轨迹比例、最大 bbox 占比和速度跳变次数。

## 2. 当前过滤策略

默认诊断过滤参数：

```yaml
confidence_threshold: 0.35
min_bbox_area_ratio: 0.00002
max_bbox_area_ratio: 0.18
min_track_age: 8
max_velocity_delta_norm: 2500.0
tracker_type: simple_iou
```

含义：

- `min_bbox_area_ratio`: 去掉极小检测噪声。
- `max_bbox_area_ratio`: 保护近景大框，默认不画预测线。
- `min_track_age`: 轨迹稳定后才采样或画预测。
- `max_velocity_delta_norm`: 过滤明显 ID switch 或 tracker 跳变。
- `tracker_type`: 支持 `simple_iou`、`sort_like` 和 `byte_track`；A/B 时只切换 tracker，其他变量保持不变。

`sort_like` 是仓库内的 SORT 风格实现；`byte_track` 使用 Ultralytics ByteTrack，并按类别独立关联以避免人车 ID 互换。两者都保持现有 `TrackObservation` 和模型接口不变。

## 3. Artifact Audit

```powershell
python scripts/audit_prediction_artifacts.py `
  --config configs/diagnostic_set.yaml `
  --output-json outputs/diagnostics/artifact_audit.json `
  --output-md outputs/diagnostics/artifact_audit.md
```

重点检查：

- 诊断视频和样本是否存在。
- `history/future` 长度是否匹配。
- checkpoint 是否能加载。
- `future_steps` 是否一致。
- `agent_centric` 是否被错误用于像素视频。
- 质量特征 schema 是否一致。

当前期望：无 warning。

## 4. Baseline Comparison

```powershell
python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto
```

当前结果：

| Label | Domain | ADE | FDE | CV ADE | CV FDE | FDE gain |
|---|---|---:|---:|---:|---:|---:|
| `kitti_v2_current` | KITTI pixel | 4.8673 | 8.4089 | 8.0589 | 15.4156 | 7.0067 |
| `target_domain_finetune` | public-video pixel | 10.1820 | 14.9319 | 39.4198 | 64.6539 | 49.7219 |

结论：当前 target-domain checkpoint 在目标域伪标签验证上明显优于常速度 baseline。

## 5. 三路 A/B 视频

```powershell
python scripts/render_diagnostic_ab_videos.py --config configs/diagnostic_set.yaml
```

输出目录：

- `outputs/effect_videos/diagnostic_ab/`

颜色约定：

- 白色：历史轨迹
- 青色：常速度 baseline
- 橙色：KITTI checkpoint
- 绿色：target-domain checkpoint

当前生成结果：

| Clip | Frames | Tracks | Note |
|---|---:|---:|---|
| `day_highway` | 295 | 95 | 无明显近景大框保护触发 |
| `night_traffic` | 447 | 114 | 近景大框保护触发 123 次，跳过预测 116 次 |
| `crowded_intersection` | 450 | 176 | 拥挤遮挡明显，仍有速度跳变和短轨迹 |

## 6. 当前判断

1. 模型指标已经不是主要短板：target-domain checkpoint 明显优于常速度 baseline。
2. 视频观感问题主要来自检测框过大、近景透视、ID 抖动、短轨迹和遮挡。
3. `sort_like` 未通过固定门禁；类别隔离 `byte_track` 已通过 public-v2 固定规则，下一版数据与 serving 优先验证该后端。
4. 只有在同域稳定评估下仍输给常速度 baseline，才考虑模型结构改动。

## 7. Tracker A/B 自动化

```powershell
python scripts/run_tracker_ab.py --config configs/diagnostic_set.yaml
```

输出：

- `outputs/diagnostics/tracker_ab/tracker_ab.json`
- `outputs/diagnostics/tracker_ab/tracker_ab.md`

当前结果：

| Clip | 样本变化 | Track 变化 | 短轨迹比例变化 | 速度跳变变化 | ID switch proxy 变化 | 建议 |
|---|---:|---:|---:|---:|---:|---|
| `day_highway` | 2 | -2 | -0.0212 | 0 | -2 | `sort_like` 可继续验证 |
| `night_traffic` | 6 | -3 | -0.0214 | -1 | 0 | `sort_like` 可继续验证 |
| `crowded_intersection` | 25 | -4 | 0.0005 | 0 | 6 | 保留 `simple_iou` |

结论：`sort_like` 还不能作为全局默认值。下一轮优先处理拥挤场景的 track lifecycle 和过滤阈值。

## 8. 后续实验规则

每轮实验只改一个变量：

- tracker 参数或 tracker 类型，优先只改 `tracker_type`
- bbox/track/速度过滤阈值
- 质量特征 schema
- checkpoint
- 目标域微调数据量

每轮必须记录：

- 配置文件
- checkpoint 路径
- 数据域
- 指标表
- A/B 视频路径
- 主观失败案例描述
