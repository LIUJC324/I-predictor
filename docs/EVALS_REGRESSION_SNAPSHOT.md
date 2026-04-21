# 离线验证回归快照（PLANNING §8 T2）

> **说明**：**KITTI** 下列主表为 **v2 Transformer**、`run_20260420_234823/best.pt` 于 2026-04-20 复现的 `eval_motion_predictor` 输出。**训练时验证**（`by_session`、`num_val=9006`）与 **回归配置**（固定 `val_sessions`）口径不同，数值不可直接等同。旧权重已删除的 `run_20260416_173002` 等指标见文末「历史备忘」。**AV2** 当前仓库无对应新 `best.pt`，表中为历史备忘；有新权重后请重跑 eval 并更新。

本页记录**固定配置 + 固定 checkpoint** 下 `scripts/eval_motion_predictor.py` 的输出，便于日后对比。复现命令见 **`docs/CHECKPOINT_MATRIX.md`** 底部。

## 快照元数据

- **记录日期**：2026-04-20（以本仓库执行时刻为准）  
- **机器**：本地 Windows；`--device auto` → CUDA  

---

## KITTI（当前）：`run_20260420_234823/best.pt`

- **配置**：`configs/regression/kitti_eval_run_20260416_173002.yaml`（`model` 与 `default_motion_predictor` / `resolved_config` 对齐：`transformer_fusion`、`hidden_dim: 128` 等）  
- **Checkpoint**：`outputs/train_runs/run_20260420_234823/best.pt`  
- **验证集**：`val_sessions` = `0002`, `0003`, `0009`, `0012`（4385 条；`val_batches` 138）  

**命令**：

```powershell
Set-Location d:\i-predictor
python scripts/eval_motion_predictor.py --config configs/regression/kitti_eval_run_20260416_173002.yaml --checkpoint outputs/train_runs/run_20260420_234823/best.pt --device auto
```

**指标**：

| ade | fde | velocity_l1 | point_rmse | cv_ade | cv_fde |
|-----|-----|-------------|------------|--------|--------|
| 4.867290305486624 | 8.408899768971015 | 13.04994829474152 | 5.057205810926963 | 8.058920319629724 | 15.415581673311165 |

**训练侧对照**（同一次训练、`training_summary.json`）：验证集 `by_session` 最佳 `best_fde` ≈ **12.8148**（`num_val` 9006）；与上表 **不同划分**，勿混读。

*注：KITTI 轨迹为像素域，ADE/FDE 单位为像素尺度，与 AV2 米制不可横向对比。*

---

## AV2（历史备忘，待新权重）

- **配置**：`configs/regression/av2_eval_run_20260418_000413.yaml`  
- **说明**：下列数值对应当时已删除的 `run_20260418_000413` 产物，**仅作文档备忘**；当前无同路径 checkpoint 时请勿当作「当前默认 AV2 权重」。

**指标**（历史）：

| ade | fde | velocity_l1 | point_rmse | cv_ade | cv_fde |
|-----|-----|-------------|------------|--------|--------|
| 1.5932232300417686 | 4.229145913974407 | 0.4224828257259631 | 2.5284561363279545 | 2.269378934055567 | 5.763668906968942 |

---

## 历史备忘：KITTI `run_20260416_173002`（旧架构 / 已删权重）

以下数值来自架构升级前、已删除的 `outputs/train_runs/run_*`，**仅作旧 run 对照**（与当前 v2 权重不可比）。

- **配置**：`configs/regression/kitti_eval_run_20260416_173002.yaml`  
- **验证集**：`val_sessions` = `0002`, `0003`, `0009`, `0012`（4385 条）  

| ade | fde | velocity_l1 | point_rmse | cv_ade | cv_fde |
|-----|-----|-------------|------------|--------|--------|
| 6.2930105614705365 | 10.058473243013673 | 15.101845820528874 | 6.147068096459776 | 8.058920319629724 | 15.415581673311165 |

---

## T4 说明

无新数据、无管线改动时，**不默认启动**长时 KITTI/AV2 加训；若本地仍有历史训练进程，按需在任务管理器中结束以释放 GPU。
