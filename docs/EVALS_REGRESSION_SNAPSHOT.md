# Eval Regression Snapshot

更新时间：2026-06-24

本页记录固定配置和固定 checkpoint 下的指标快照，用于后续判断改动是否退化。当前最重要的回归入口是：

```powershell
python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto
```

输出：

- `outputs/diagnostics/baseline_comparison.json`
- `outputs/diagnostics/baseline_comparison.md`

## Current Baseline Comparison

| Label | Domain | ADE | FDE | CV ADE | CV FDE | FDE gain |
|---|---|---:|---:|---:|---:|---:|
| `kitti_v2_current` | KITTI pixel | 4.8673 | 8.4089 | 8.0589 | 15.4156 | 7.0067 |
| `target_domain_finetune` | public-video pixel | 10.1820 | 14.9319 | 39.4198 | 64.6539 | 49.7219 |

结论：

- `target_domain_finetune` 是当前主展示模型。
- 在目标域伪标签验证上，它明显优于常速度 baseline。
- 后续如果 tracker/filter 改动导致样本重建或重新微调，必须重新跑本命令并更新此表。

## Reproduce Individual KITTI Eval

```powershell
python scripts/eval_motion_predictor.py `
  --config configs/regression/kitti_eval_run_20260416_173002.yaml `
  --checkpoint outputs/train_runs/run_20260420_234823/best.pt `
  --device auto
```

说明：KITTI 轨迹是像素域，ADE/FDE 单位为像素尺度，不能和 AV2 米制指标横向比较。

## Historical Notes

- 旧 AV2 结果属于 agent-centric 米制离线方向，当前仓库没有把它作为公开视频展示默认权重。
- 旧 `run_20260416_173002` 等早期权重只保留为历史备忘，不作为当前默认 checkpoint。
- 当前公开视频展示结论以 `configs/diagnostic_set.yaml`、`configs/baseline_comparison.yaml` 和本页主表为准。
