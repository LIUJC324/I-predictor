#!/usr/bin/env python3
"""
下载若干 Mixkit 交通/街景短片（Free License），逐段跑 YOLO→motion 样本，再合并为一条 JSONL 供微调。

依赖：同 public_video_to_motion_finetune.py（ultralytics、opencv、torch）。

示例：
  py -3 scripts/build_mixkit_open_video_pack.py --output-root datasets/motion_samples/open_mixkit_pack --max-frames 300 --device cpu
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# (mixkit_id, session_id_suffix, 页面标题简述) — 直链格式见 https://assets.mixkit.co/videos/{id}/{id}-720.mp4
MIXKIT_PRESETS: list[tuple[int, str, str]] = [
    (4331, "traffic_rainy_night", "Traffic on a rainy night"),
    (42368, "highway_sunny", "Traveling on the highway on a sunny day"),
    # 4000 为「fast motion」快剪，目标停留帧少，叠画预览易缺轨迹；训练仍可用，定性演示优先用 4331/4332 等常速素材。
    (4000, "busy_street_fast", "Busy street in the city (fast motion)"),
    (4332, "times_square_rainy_night", "Times Square during a rainy night"),
    (42039, "night_traffic_car_view", "View from inside a car in night traffic"),
]


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as resp, dest.open("wb") as fp:
        fp.write(resp.read())


def _rebuild_pack_samples_from_frames(root: Path) -> None:
    """Regenerate per-clip motion_samples.jsonl from frames.jsonl and merge (no YOLO)."""
    sample_paths: list[Path] = []
    for mid, slug, _title in MIXKIT_PRESETS:
        clip_dir = root / "clips" / f"mixkit_{mid}_{slug}"
        frames_path = clip_dir / "frames.jsonl"
        samples_path = clip_dir / "motion_samples.jsonl"
        if not frames_path.is_file():
            raise FileNotFoundError(f"missing frames.jsonl (run full pack build first): {frames_path}")
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "rebuild_motion_samples_from_frames.py"),
            "--input",
            str(frames_path),
            "--output",
            str(samples_path),
            "--history",
            "8",
            "--future",
            "5",
            "--iou-threshold",
            "0.3",
            "--max-missed-frames",
            "6",
        ]
        print(json.dumps({"type": "rebuild_clip", "cmd": cmd}, ensure_ascii=False))
        subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))
        sample_paths.append(samples_path)

    merged = root / "merged_motion_samples_occlproxy.jsonl"
    merge_cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "merge_motion_samples_jsonl.py"),
        "--output",
        str(merged),
        "--inputs",
        *[str(p) for p in sample_paths],
    ]
    subprocess.run(merge_cmd, check=True, cwd=str(PROJECT_ROOT))

    rel_merged = merged.relative_to(PROJECT_ROOT)
    yaml_text = f"""# 由 build_mixkit_open_video_pack.py --rebuild-from-frames-only 生成：frames 重采样 + 合并（含 tracker 遮挡代理）。
# 模型为 v2 Transformer 基线；与旧 GRU checkpoint 不兼容，需从零训练（可在 train 段自行加 resume_from）。
project_name: i_predictor_open_mixkit_occlproxy_finetune
seed: 42

data:
  samples_path: ./{rel_merged.as_posix()}
  val_ratio: 0.15
  split_mode: random
  spatial_size: 32
  spatial_channels: 6
  motion_dt: 0.1
  quality_feature_schema: legacy_v1
  log_constant_velocity_baseline: true

model:
  architecture: transformer_fusion
  state_dim: 10
  quality_dim: 6
  error_dim: 4
  hidden_dim: 128
  future_steps: 5
  spatial_channels: 6
  transformer_layers: 3
  transformer_heads: 8
  transformer_ff_dim: 512
  dropout: 0.1
  max_history_len: 32

train:
  epochs: 20
  batch_size: 16
  num_workers: 0
  lr: 0.00005
  weight_decay: 0.0001
  point_loss_weight: 1.0
  velocity_loss_weight: 0.2
  uncertainty_loss_weight: 0.0
  lr_scheduler: cosine
  warmup_epochs: 2
  min_lr_ratio: 0.1
  grad_clip_norm: 1.0
  early_stop_patience: 0
  tensorboard: false
  amp: true
  device: auto
  output_dir: ./outputs/train_runs
"""
    finetune_yaml = root / "finetune_merged_mixkit_occlproxy.yaml"
    finetune_yaml.write_text(yaml_text, encoding="utf-8")

    print(
        json.dumps(
            {
                "type": "mixkit_pack_rebuild_done",
                "merged_samples": str(merged),
                "finetune_config": str(finetune_yaml),
                "num_clips": len(sample_paths),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "motion_samples" / "open_mixkit_pack",
        help="Root folder for clips + merged jsonl.",
    )
    p.add_argument("--max-frames", type=int, default=300, help="Per-clip frame cap for YOLO pass.")
    p.add_argument("--yolo-model", type=str, default="yolo11n.pt")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--skip-download", action="store_true", help="Reuse existing source.mp4 under each clip dir.")
    p.add_argument(
        "--rebuild-from-frames-only",
        action="store_true",
        help=(
            "Skip download and YOLO; for each clip use existing frames.jsonl to regenerate motion_samples.jsonl "
            "(e.g. after tracker occlusion-proxy changes), then merge and write finetune_merged_mixkit_occlproxy.yaml."
        ),
    )
    args = p.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    if args.rebuild_from_frames_only:
        _rebuild_pack_samples_from_frames(root)
        return

    manifest = {
        "license_note": "https://mixkit.co/license/#videoFree",
        "clips": [],
    }
    sample_paths: list[Path] = []

    for mid, slug, title in MIXKIT_PRESETS:
        url = f"https://assets.mixkit.co/videos/{mid}/{mid}-720.mp4"
        clip_dir = root / "clips" / f"mixkit_{mid}_{slug}"
        video_path = clip_dir / "source.mp4"
        session_id = f"mixkit_{mid}_{slug}"

        if not args.skip_download or not video_path.is_file():
            print(json.dumps({"download": url, "dest": str(video_path)}, ensure_ascii=False))
            download(url, video_path)

        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "public_video_to_motion_finetune.py"),
            "--video",
            str(video_path),
            "--output-dir",
            str(clip_dir),
            "--session-id",
            session_id,
            "--max-frames",
            str(int(args.max_frames)),
            "--yolo-model",
            args.yolo_model,
            "--device",
            args.device,
            "--conf",
            str(args.conf),
            "--skip-train",
        ]
        print(json.dumps({"subprocess": cmd}, ensure_ascii=False))
        subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))

        samples = clip_dir / "motion_samples.jsonl"
        if not samples.is_file():
            raise RuntimeError(f"missing samples: {samples}")
        sample_paths.append(samples)
        manifest["clips"].append({"mixkit_id": mid, "slug": slug, "title": title, "page": f"https://mixkit.co/", "samples": str(samples)})

    merged = root / "merged_motion_samples.jsonl"
    merge_cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "merge_motion_samples_jsonl.py"),
        "--output",
        str(merged),
        "--inputs",
        *[str(p) for p in sample_paths],
    ]
    subprocess.run(merge_cmd, check=True, cwd=str(PROJECT_ROOT))

    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # 生成 finetune yaml：v2 Transformer 基线（与旧 GRU KITTI 权重不兼容；需从零训或自行改 resume + legacy 配置）
    rel = merged.relative_to(PROJECT_ROOT)
    yaml_text = f"""# 由 build_mixkit_open_video_pack.py 生成：多段 Mixkit + YOLO 伪标签合并。
project_name: i_predictor_open_mixkit_pack_finetune
seed: 42

data:
  samples_path: ./{rel.as_posix()}
  val_ratio: 0.15
  split_mode: random
  spatial_size: 32
  spatial_channels: 6
  motion_dt: 0.1
  quality_feature_schema: legacy_v1
  log_constant_velocity_baseline: true

model:
  architecture: transformer_fusion
  state_dim: 10
  quality_dim: 6
  error_dim: 4
  hidden_dim: 128
  future_steps: 5
  spatial_channels: 6
  transformer_layers: 3
  transformer_heads: 8
  transformer_ff_dim: 512
  dropout: 0.1
  max_history_len: 32

train:
  epochs: 20
  batch_size: 16
  num_workers: 0
  lr: 0.00005
  weight_decay: 0.0001
  point_loss_weight: 1.0
  velocity_loss_weight: 0.2
  uncertainty_loss_weight: 0.0
  lr_scheduler: cosine
  warmup_epochs: 2
  min_lr_ratio: 0.1
  grad_clip_norm: 1.0
  early_stop_patience: 0
  tensorboard: false
  amp: true
  device: auto
  output_dir: ./outputs/train_runs
"""
    finetune_yaml = root / "finetune_merged_mixkit.yaml"
    finetune_yaml.write_text(yaml_text, encoding="utf-8")

    print(
        json.dumps(
            {
                "type": "mixkit_pack_done",
                "merged_samples": str(merged),
                "finetune_config": str(finetune_yaml),
                "manifest": str(root / "manifest.json"),
                "num_clips": len(sample_paths),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
