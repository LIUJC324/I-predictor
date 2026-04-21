# Checkpoint 矩阵（PLANNING §8 T1）

用于选择**与数据域一致**的权重，避免 AV2 权重叠 KITTI 式实拍等混用误解。评测配置见 `configs/regression/`。

**架构**：仓库仅 **`TransformerFusionPredictor`（v2）**。下表为当前推荐权重；新训出 `run_*` 后请同步更新路径与 `docs/EVALS_REGRESSION_SNAPSHOT.md`。

| 推荐标签 | 路径 | 数据域 | `agent_centric` | `future_steps` | `hidden_dim` | `motion_dt` | 推荐用途 |
|----------|------|--------|-----------------|----------------|--------------|-------------|----------|
| **KITTI-v2-20260420** | `outputs/train_runs/run_20260420_234823/best.pt` | KITTI tracking → 像素平面 JSONL | 否 | 5 | 128 | 0.1 | 实拍叠画、`configs/regression/kitti_eval_run_20260416_173002.yaml`（`model` 需与训练一致） |
| *（待填）* | `outputs/train_runs/run_*/best.pt` | AV2 motion JSONL | 是 | 与 yaml 一致 | 与 yaml 一致 | 0.1 | 离线 AV2 指标、`configs/regression/av2_eval_run_20260418_000413.yaml` |
| *（待填）* | `outputs/train_runs/run_*/best.pt` | Mixkit / 伪标签 JSONL | 否 | 5 | 与 yaml 一致 | 0.1 | 网络视频同域叠画与伪标签 val |

**勿混用**：同一实拍 A/B 只改 checkpoint 时，应 **KITTI vs KITTI** 或 **明确两套后处理参数** 的 AV2 vs AV2，不要无说明地切换域。

---

## 实拍 / 效果视频 A/B 协议（PLANNING §8 T3）

每次对比固定以下项，只改 `checkpoint`（或只改 `agent_centric_local_scale` 作单变量）：

1. **输入视频**：同一路径、同一片段（**优先使用许可允许再利用的公开素材**，并记录来源）。  
2. **检测**：同一 `yolo11n.pt`（或你指定的权重）、同一 `--conf-thres`。  
3. **跟踪**：同一 `SimpleTrackManager` 参数（`--tracker-iou-thres`、`--history-size`）。  
4. **脚本**：`scripts/generate_model_effect_video.py`；`--spatial-source`、`--velocity-smooth` 一致。  
5. **AV2 权重时**：固定 `--agent-centric-local-scale`（默认 20 或你标定的值），并在笔记中记录。

产出：输出 mp4 路径 + 时间戳 + 所用命令行，便于回归。成片默认目录为 **`outputs/effect_videos/`**（与 `outputs/train_runs/` 并列，同属 `outputs/`）。

---

## 一键 eval（PLANNING §8 T2）

```powershell
Set-Location d:\i-predictor

py -3 scripts/eval_motion_predictor.py --config configs/regression/kitti_eval_run_20260416_173002.yaml --checkpoint outputs/train_runs/run_20260420_234823/best.pt --device auto

py -3 scripts/eval_motion_predictor.py --config configs/regression/av2_eval_run_20260418_000413.yaml --checkpoint <AV2训练产出的best.pt> --device auto
```

最新数值见 **`docs/EVALS_REGRESSION_SNAPSHOT.md`**（若尚未用新权重重跑，表中可能为历史记录）。

---

## 公开视频伪标签流水线（无自采）

一键从 **Mixkit 默认可下载短片**（或其它 `--video`）生成 motion JSONL 并可选微调，见 **`docs/PUBLIC_VIDEO_PIPELINE.md`**。
