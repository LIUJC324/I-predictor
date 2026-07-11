# Checkpoint 版本矩阵

更新时间：2026-07-11

本文记录常用 checkpoint 的数据域、坐标约定和推荐用途。做展示或写结论前，先确认 checkpoint 与数据域一致。

## 当前推荐权重

| Label | Checkpoint | Domain | Coordinate | Agent-centric | Future steps | Motion dt | Recommended use |
|---|---|---|---|---:|---:|---:|---|
| `kitti_v2_current` | `outputs/train_runs/run_20260420_234823/best.pt` | KITTI tracking | pixel | false | 5 | 0.1 | KITTI 像素域回归、公开视频展示 baseline |
| `target_domain_finetune` | `outputs/train_runs/run_20260624_010107/best.pt` | Mixkit/public-video pseudo labels | pixel | false | 5 | 0.1 | 当前主展示模型、公开视频像素域 A/B |
| `public_v2_bytetrack` | `outputs/train_runs/run_20260710_201437/best.pt` | public-video v2 ByteTrack pseudo labels | pixel | false | 5 | 0.1 | ByteTrack serving 候选与正式回归 |

对应配置：

- `kitti_v2_current`: `configs/regression/kitti_eval_run_20260416_173002.yaml`
- `target_domain_finetune`: `configs/target_domain_finetune.yaml`
- `public_v2_bytetrack`: `configs/target_domain_finetune_public_v2_bytetrack_session_split.yaml`

正式运行通过 `configs/checkpoint_registry.yaml` 选择 profile：

| Profile | Primary | Fallback | Tracker | 默认阈值 | 正式门禁 |
|---|---|---|---|---:|---|
| `stable_general_pixel` | `target_domain_v1_20260624` | `kitti_v2_20260420` | `simple_iou` | `43.215626` | 允许显式 fallback |
| `bytetrack_public_v2` | `public_v2_bytetrack_20260710` | `target_domain_v1_20260624` | `byte_track` | `51.155007` | 回归/稳定性禁止静默 fallback |
| `kitti_offline` | `kitti_v2_20260420` | 无 | `simple_iou` | `0` | 仅 KITTI 离线回归 |

运行审计：

```powershell
python scripts/audit_checkpoint_registry.py --registry configs/checkpoint_registry.yaml
```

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
| `public_v2_bytetrack` | 15.4678 | 23.0342 | 43.0621 | 69.9091 | 46.8749 |

## 安全使用规则

1. 公开视频展示默认使用 `target_domain_finetune`，并与 `kitti_v2_current` 做 A/B。
2. 不要把 AV2 agent-centric 权重直接叠画到像素平面公开视频上。
3. 同一轮 A/B 只改一个变量：checkpoint、tracker、过滤阈值或质量特征。
4. 每次生成展示视频时保留命令、配置和输出路径。
5. 新训练出的 `best.pt` 先写入 checkpoint 注册表并记录 SHA-256、契约、生命周期和已知风险，再更新本页与回归配置。
6. 正式 serving 使用 `--checkpoint-profile`；直接路径模式仅用于历史实验，并视为未验证输入。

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
