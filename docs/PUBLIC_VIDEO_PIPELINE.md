# 公开视频 → 伪标签 motion JSONL → 微调（无自采实拍）

一键脚本：**`scripts/public_video_to_motion_finetune.py`**

## 做什么

1.（可选）从 **Mixkit** 下载已授权短片，或你自备 `--video` mp4。  
2. 用 **Ultralytics YOLO** 逐帧检测，写出 `yolo_per_frame.jsonl`（`per_frame` 格式，与 `prepare_motion_samples_from_yolo.py` 兼容）。  
3. 调用 **`prepare_motion_samples_from_yolo.py`** 生成 `frames.jsonl` 与 **`motion_samples.jsonl`**。  
4. 在输出目录生成 **`finetune_public_video.yaml`**（`split_mode: random`，`motion_dt ≈ 1/fps`，从 KITTI `173002` 等权重 `--reinit-schedule` 微调）。  
5. 默认继续跑 **`train_motion_predictor.py`**；若只造数据加 **`--skip-train`**。

## 许可与来源

默认素材：**Mixkit #4331**（Traffic on a rainy night）。输出目录内会写 **`source_note.txt`**；使用条款见：<https://mixkit.co/license/#videoFree>。

## 命令示例

```powershell
Set-Location d:\i-predictor

# 仅下载 + 造样本 + 写 yaml，不训练（先 smoke）
py -3 scripts/public_video_to_motion_finetune.py --download-default --output-dir datasets/motion_samples/public_mixkit_default --skip-train

# 全量默认帧数（约 450）+ 微调 12 epoch（需 GPU 时可改 --train-device）
py -3 scripts/public_video_to_motion_finetune.py --download-default --output-dir datasets/motion_samples/public_mixkit_default --epochs 12 --device cuda:0 --train-device auto

# 自备视频
py -3 scripts/public_video_to_motion_finetune.py --video path\to\clip.mp4 --output-dir datasets/motion_samples/my_clip --epochs 12 --skip-train
```

常用参数：`--yolo-model`、`--conf`、`--max-frames`、`--init-checkpoint`（可选；传入则写入 yaml 的 `train.resume_from`）。

## 多段合并（增多样场景）

- **`scripts/build_mixkit_open_video_pack.py`**：自动下载多段 Mixkit 交通/街景短片 → 各生成 `motion_samples.jsonl` → **`merge_motion_samples_jsonl.py`** 合并 → 写出 **`finetune_merged_mixkit.yaml`**。  
- 更大体量开放集（BDD100K、JAAD 等）见 **`docs/OPEN_VIDEO_DATASETS.md`**，下载后仍用本节的 **`--video`** 流程逐段处理再合并。

## 注意

- **伪标签**噪声大，验证集若过小（短片段 + `random` 划分），`ADE/FDE` 可能异常，属预期；**加长 `--max-frames`** 或换多段视频合并 JSONL 后再训更稳。  
- 与 **AV2 agent-centric** 权重混用需单独设计配置，本流水线默认对齐 **KITTI 像素域** 微调。
