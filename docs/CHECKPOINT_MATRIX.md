# Checkpoint Matrix

更新时间：2026-06-24

本文记录常用 checkpoint 的数据域、坐标约定和推荐用途。做展示或写结论前，先确认 checkpoint 与数据域一致。

## 当前推荐权重

| Label | Checkpoint | Domain | Coordinate | Agent-centric | Future steps | Motion dt | Recommended use |
|---|---|---|---|---:|---:|---:|---|
| `kitti_v2_current` | `outputs/train_runs/run_20260420_234823/best.pt` | KITTI tracking | pixel | false | 5 | 0.1 | KITTI 像素域回归、公开视频展示 baseline |
| `target_domain_finetune` | `outputs/train_runs/run_20260624_010107/best.pt` | Mixkit/public-video pseudo labels | pixel | false | 5 | 0.1 | 当前主展示模型、公开视频像素域 A/B |

对应配置：

- `kitti_v2_current`: `configs/regression/kitti_eval_run_20260416_173002.yaml`
- `target_domain_finetune`: `configs/target_domain_finetune.yaml`

## 当前指标快照

运行：

```powershell
python scripts/run_baseline_comparison.py --config configs/baseline_comparison.yaml --device auto
```

当前结果：

| Label | ADE | FDE | CV ADE | CV FDE | FDE gain |
|---|---:|---:|---:|---:|---:|
| `kitti_v2_current` | 4.8673 | 8.4089 | 8.0589 | 15.4156 | 7.0067 |
| `target_domain_finetune` | 10.1820 | 14.9319 | 39.4198 | 64.6539 | 49.7219 |

## Safe Usage Rules

1. 公开视频展示默认使用 `target_domain_finetune`，并与 `kitti_v2_current` 做 A/B。
2. 不要把 AV2 agent-centric 权重直接叠画到像素平面公开视频上。
3. 同一轮 A/B 只改一个变量：checkpoint、tracker、过滤阈值或质量特征。
4. 每次生成展示视频时保留命令、配置和输出路径。
5. 如果新训练出 `best.pt`，必须同步更新本页、`configs/baseline_comparison.yaml` 和 `docs/EVALS_REGRESSION_SNAPSHOT.md`。

## Diagnostic A/B Protocol

固定诊断集配置：

```powershell
python scripts/build_diagnostic_set.py --config configs/diagnostic_set.yaml
```

生成三路视频：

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

## AV2 Note

AV2 Motion Forecasting 是米制/agent-centric 方向的离线研究数据域。它可以用于论文式指标或后续结构实验，但当前大创展示主线采用像素平面公开视频，不把 AV2 checkpoint 作为主展示权重。
