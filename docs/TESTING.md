# 测试与展示

本页记录当前项目的最小验证、指标回归和视频展示检查。所有命令默认在仓库根目录执行。

## 1. 基础链路烟测

```powershell
python scripts/smoke_test_pipeline.py
```

验证内容：

- 模拟检测输入可转换为 `FrameDetections`。
- `SimpleTrackManager` 可生成轨迹、速度和质量特征。
- `build_motion_prediction_dataset.py` 可生成 `history/future` motion samples。
- 模型 forward shape 正常。

输出：

- `outputs/smoke_tests/smoke_test_summary.json`
- `outputs/smoke_tests/latest_frames.jsonl`
- `outputs/smoke_tests/motion_samples.jsonl`

## 2. 诊断集构建

```powershell
python scripts/build_diagnostic_set.py --config configs/diagnostic_set.yaml
```

验证内容：

- 3 段固定公开视频能被 YOLO 读取并生成 `frames.jsonl`。
- 同一套 bbox/track/速度过滤参数能用于样本生成。
- manifest 中记录命令、帧数、样本数、FPS、track 统计。

输出：

- `outputs/diagnostics/public_video_v1/diagnostic_manifest.json`
- 每段视频目录下的 `frames.jsonl`、`motion_samples.jsonl`、`source_note.txt`

## 3. Artifact Audit

```powershell
python scripts/audit_prediction_artifacts.py `
  --config configs/diagnostic_set.yaml `
  --output-json outputs/diagnostics/artifact_audit.json `
  --output-md outputs/diagnostics/artifact_audit.md
```

检查内容：

- 诊断视频和样本是否存在。
- `history/future` 长度是否匹配配置。
- checkpoint 是否能加载。
- checkpoint 的 `future_steps`、`agent_centric`、质量特征 schema 是否与诊断集说明一致。

当前期望：无 warning。

## 4. Baseline Comparison

```powershell
python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto
```

输出：

- `outputs/diagnostics/baseline_comparison.json`
- `outputs/diagnostics/baseline_comparison.md`

当前关键结果：

- target-domain checkpoint FDE: `14.9319`
- constant-velocity FDE: `64.6539`
- FDE gain: `49.7219`

## 5. 三路 A/B 视频

```powershell
python scripts/render_diagnostic_ab_videos.py --config configs/diagnostic_set.yaml
```

输出目录：

- `outputs/effect_videos/diagnostic_ab/`

视频颜色约定：

- 白色：历史轨迹
- 青色：常速度 baseline
- 橙色：KITTI checkpoint
- 绿色：target-domain checkpoint

每个视频旁边会生成 `*.diagnostics.json`，记录 track 数、短轨迹比例、最大 bbox 占比、大框跳过次数和速度跳变次数。

## 6. 人工检查清单

每次展示前至少检查：

1. 视频不是黑屏，叠画文字和轨迹线可见。
2. 近景大框没有画出夸张预测线。
3. 夜间和拥挤场景中短轨迹误触发是否明显。
4. target-domain 绿色轨迹是否整体比 KITTI 橙色轨迹更贴近伪标签趋势。
5. `baseline_comparison.md` 与展示 checkpoint 路径一致。

## 7. 不要误读的内容

- 公开视频伪标签不是人工真值，不能作为安全指标。
- 像素轨迹不是世界坐标，不能直接作为车辆控制轨迹。
- AV2 agent-centric 指标不能直接和像素域视频叠画混用。
