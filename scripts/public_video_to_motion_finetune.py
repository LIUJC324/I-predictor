#!/usr/bin/env python3
"""
公开视频 → YOLO 逐帧检测 JSONL → motion 样本 JSONL →（可选）从 KITTI 权重短微调。

默认可下载 Mixkit 授权素材（交通夜景，见脚本内 SOURCE_NOTE），也可自备 --video。
依赖：opencv-python、ultralytics、torch（与仓库其余脚本一致）。

示例（只构建数据，不训练）：
  py -3 scripts/public_video_to_motion_finetune.py --download-default --output-dir datasets/motion_samples/public_mixkit --skip-train

示例（下载 + 构建 + 微调 12 epoch，从零训练 v2 Transformer）：
  py -3 scripts/public_video_to_motion_finetune.py --download-default --output-dir datasets/motion_samples/public_mixkit --epochs 12

若要从已有 **同架构** v2 checkpoint 热启动，传入 ``--init-checkpoint``（yaml 中会写入 ``train.resume_from``）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
YOLO_CONFIG_DIR = PROJECT_ROOT / "outputs" / "runtime" / "ultralytics"
YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))

# Mixkit「Traffic on a rainy night」720p 直链；页面与许可说明见 CHECKPOINT_MATRIX / 仓库文档。
DEFAULT_VIDEO_URL = "https://assets.mixkit.co/videos/4331/4331-720.mp4"
SOURCE_NOTE = (
    "Mixkit stock video #4331 «Traffic on a rainy night»; "
    "license: https://mixkit.co/license/#videoFree"
)

TRACKABLE = {"person", "car", "truck", "bus", "motorcycle", "bicycle"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, default=None, help="Input mp4; omit if using --download-default.")
    p.add_argument(
        "--download-default",
        action="store_true",
        help=f"Download default Mixkit clip to --output-dir / source.mp4 ({SOURCE_NOTE})",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for video (if downloaded), yolo.jsonl, frames.jsonl, samples.jsonl, train yaml.",
    )
    p.add_argument("--yolo-model", type=str, default="yolo11n.pt", help="Ultralytics YOLO weights.")
    p.add_argument("--device", type=str, default="cpu", help="YOLO predict device (cpu recommended for portability).")
    p.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold.")
    p.add_argument("--min-bbox-area-ratio", type=float, default=0.0, help="Drop YOLO boxes smaller than this frame-area ratio.")
    p.add_argument("--max-bbox-area-ratio", type=float, default=1.0, help="Drop YOLO boxes larger than this frame-area ratio.")
    p.add_argument("--max-frames", type=int, default=450, help="Max frames to scan from video.")
    p.add_argument("--history", type=int, default=8, help="History length for generated motion samples.")
    p.add_argument("--future", type=int, default=5, help="Future length for generated motion samples.")
    p.add_argument("--tracker-type", choices=("simple_iou", "sort_like", "byte_track"), default="simple_iou", help="Tracker backend for sample generation.")
    p.add_argument("--tracker-iou-threshold", type=float, default=0.3, help="Simple tracker IoU threshold.")
    p.add_argument("--max-missed-frames", type=int, default=6, help="Simple tracker max missed frames.")
    p.add_argument("--sort-second-stage-iou", type=float, default=0.15, help="Low-confidence second-stage IoU for sort_like tracker.")
    p.add_argument("--sort-high-confidence", type=float, default=0.5, help="High-confidence threshold for sort_like matching.")
    p.add_argument("--sort-max-center-distance", type=float, default=180.0, help="Max predicted-center distance for sort_like matching.")
    p.add_argument("--center-fallback-distance", type=float, default=0.0, help="Optional simple_iou center-distance fallback; <=0 disables.")
    p.add_argument("--center-fallback-min-iou", type=float, default=0.0, help="Minimum IoU required before simple_iou center fallback may match.")
    p.add_argument("--center-fallback-max-speed", type=float, default=0.0, help="Max fallback center speed in px/s; <=0 disables.")
    p.add_argument("--center-fallback-max-scale-ratio", type=float, default=0.0, help="Max fallback bbox width/height ratio change; <=0 disables.")
    p.add_argument("--center-fallback-min-velocity-cosine", type=float, default=-1.0, help="Minimum cosine between previous and fallback velocity; <-1 disables.")
    p.add_argument("--min-track-age", type=int, default=1, help="Drop samples whose last history point is younger than this track age.")
    p.add_argument(
        "--max-velocity-delta-norm",
        type=float,
        default=0.0,
        help="Drop samples whose last history velocity jump exceeds this px/s threshold; <=0 disables.",
    )
    p.add_argument("--session-id", type=str, default="mixkit_traffic_4331", help="session_id for all rows (random split ok).")
    p.add_argument("--skip-train", action="store_true", help="Only build JSONL + motion samples; do not run train_motion_predictor.")
    p.add_argument("--epochs", type=int, default=12, help="Finetune epochs when not --skip-train.")
    p.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="可选：初始权重路径；架构须与 yaml 中 model.architecture 一致（旧 GRU 权重见 legacy 配置）。默认不写 resume，从零训练。",
    )
    p.add_argument("--train-device", type=str, default="auto", help="Training device override for train script.")
    return p.parse_args()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"type": "download", "url": url, "dest": str(dest)}, ensure_ascii=False))
    with urllib.request.urlopen(url, timeout=120) as resp, dest.open("wb") as out:
        out.write(resp.read())


def bbox_area_ratio(bbox: list[float], width: int, height: int) -> float:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return area / max(1.0, float(width) * float(height))


def run_yolo_jsonl(
    *,
    video_path: Path,
    yolo_jsonl: Path,
    session_id: str,
    yolo_model: str,
    device: str,
    conf: float,
    min_bbox_area_ratio: float,
    max_bbox_area_ratio: float,
    max_frames: int,
) -> dict:
    import cv2
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3:
        fps = 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    model = YOLO(yolo_model)
    yolo_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_frames = 0
    n_dets = 0
    raw_dets = 0
    filtered_tiny = 0
    filtered_large = 0

    with yolo_jsonl.open("w", encoding="utf-8") as fp:
        frame_idx = 0
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            det_result = model.predict(source=frame, conf=conf, device=device, verbose=False)[0]
            detections = []
            for box in det_result.boxes:
                cid = int(box.cls.item())
                name = str(det_result.names.get(cid, str(cid))).lower()
                if name not in TRACKABLE:
                    continue
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                raw_dets += 1
                area_ratio = bbox_area_ratio(xyxy, w, h)
                if area_ratio < float(min_bbox_area_ratio):
                    filtered_tiny += 1
                    continue
                if area_ratio > float(max_bbox_area_ratio):
                    filtered_large += 1
                    continue
                detections.append(
                    {
                        "bbox": xyxy,
                        "confidence": float(box.conf.item()),
                        "class_id": cid,
                        "class_name": name,
                        "bbox_area_ratio": area_ratio,
                    }
                )
            row = {
                "session_id": session_id,
                "frame_index": frame_idx,
                "frame_timestamp": float(frame_idx) / fps,
                "image_width": w,
                "image_height": h,
                "model_version": yolo_model,
                "source_type": "public_video",
                "detections": detections,
            }
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_dets += len(detections)
            n_frames += 1
            frame_idx += 1

    cap.release()
    return {
        "num_frames": n_frames,
        "num_detections_raw_trackable": raw_dets,
        "num_detections_total": n_dets,
        "filtered_tiny_bbox": filtered_tiny,
        "filtered_large_bbox": filtered_large,
        "fps": fps,
        "width": w,
        "height": h,
    }


def run_prepare(
    yolo_jsonl: Path,
    frames_jsonl: Path,
    samples_jsonl: Path,
    fps: float,
    width: int,
    height: int,
    min_confidence: float,
    history: int,
    future: int,
    tracker_type: str,
    tracker_iou_threshold: float,
    max_missed_frames: int,
    sort_second_stage_iou: float,
    sort_high_confidence: float,
    sort_max_center_distance: float,
    center_fallback_distance: float,
    center_fallback_min_iou: float,
    center_fallback_max_speed: float,
    center_fallback_max_scale_ratio: float,
    center_fallback_min_velocity_cosine: float,
    min_bbox_area_ratio: float,
    max_bbox_area_ratio: float,
    min_track_age: int,
    max_velocity_delta_norm: float,
) -> None:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "prepare_motion_samples_from_yolo.py"),
        "--input",
        str(yolo_jsonl),
        "--frames-output",
        str(frames_jsonl),
        "--samples-output",
        str(samples_jsonl),
        "--default-session-id",
        "unused",
        "--default-fps",
        str(fps),
        "--default-width",
        str(width),
        "--default-height",
        str(height),
        "--default-model-version",
        "yolo11n",
        "--default-source-type",
        "public_video",
        "--min-confidence",
        str(min_confidence),
        "--history",
        str(history),
        "--future",
        str(future),
        "--tracker-type",
        str(tracker_type),
        "--iou-threshold",
        str(tracker_iou_threshold),
        "--max-missed-frames",
        str(max_missed_frames),
        "--sort-second-stage-iou",
        str(sort_second_stage_iou),
        "--sort-high-confidence",
        str(sort_high_confidence),
        "--sort-max-center-distance",
        str(sort_max_center_distance),
        "--center-fallback-distance",
        str(center_fallback_distance),
        "--center-fallback-min-iou",
        str(center_fallback_min_iou),
        "--center-fallback-max-speed",
        str(center_fallback_max_speed),
        "--center-fallback-max-scale-ratio",
        str(center_fallback_max_scale_ratio),
        "--center-fallback-min-velocity-cosine",
        str(center_fallback_min_velocity_cosine),
        "--min-bbox-area-ratio",
        str(min_bbox_area_ratio),
        "--max-bbox-area-ratio",
        str(max_bbox_area_ratio),
        "--min-track-age",
        str(min_track_age),
        "--max-velocity-delta-norm",
        str(max_velocity_delta_norm),
    ]
    print(json.dumps({"type": "subprocess", "cmd": cmd}, ensure_ascii=False))
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def write_train_config(
    *,
    out_yaml: Path,
    samples_path_str: str,
    motion_dt: float,
    init_checkpoint: Path | None,
    epochs: int,
    future_steps: int,
) -> None:
    resume_line = ""
    if init_checkpoint is not None:
        resume_line = f"  resume_from: {init_checkpoint.resolve().as_posix()}\n"
    # random split：单 session 伪标签数据仍可 train/val
    text = f"""# 由 scripts/public_video_to_motion_finetune.py 生成：公开视频 YOLO 伪标签微调（像素域）。
# 源说明见同目录 source_note.txt 或脚本内 SOURCE_NOTE。
project_name: i_predictor_public_video_yolo_finetune
seed: 42

data:
  samples_path: {samples_path_str}
  val_ratio: 0.15
  split_mode: random
  spatial_size: 32
  spatial_channels: 6
  motion_dt: {motion_dt}
  quality_feature_schema: legacy_v1
  log_constant_velocity_baseline: true

model:
  architecture: transformer_fusion
  state_dim: 10
  quality_dim: 6
  error_dim: 4
  hidden_dim: 128
  future_steps: {future_steps}
  spatial_channels: 6
  transformer_layers: 3
  transformer_heads: 8
  transformer_ff_dim: 512
  dropout: 0.1
  max_history_len: 32

train:
  epochs: {epochs}
  batch_size: 16
  num_workers: 0
  lr: 0.00005
  weight_decay: 0.0001
  point_loss_weight: 1.0
  velocity_loss_weight: 0.2
  uncertainty_loss_weight: 0.0
  lr_scheduler: cosine
  warmup_epochs: 1
  min_lr_ratio: 0.1
  grad_clip_norm: 1.0
  early_stop_patience: 0
  tensorboard: false
  amp: true
  device: auto
{resume_line}  output_dir: ./outputs/train_runs
"""
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    note_path = out_dir / "source_note.txt"
    note_path.write_text(SOURCE_NOTE + "\n", encoding="utf-8")

    if args.download_default:
        video_path = out_dir / "source.mp4"
        download_file(DEFAULT_VIDEO_URL, video_path)
    elif args.video is not None:
        video_path = args.video.resolve()
        if not video_path.is_file():
            raise FileNotFoundError(f"--video not found: {video_path}")
    else:
        raise SystemExit("Provide --video path or --download-default.")

    yolo_jsonl = out_dir / "yolo_per_frame.jsonl"
    frames_jsonl = out_dir / "frames.jsonl"
    samples_jsonl = out_dir / "motion_samples.jsonl"

    stats = run_yolo_jsonl(
        video_path=video_path,
        yolo_jsonl=yolo_jsonl,
        session_id=args.session_id,
        yolo_model=args.yolo_model,
        device=args.device,
        conf=args.conf,
        min_bbox_area_ratio=args.min_bbox_area_ratio,
        max_bbox_area_ratio=args.max_bbox_area_ratio,
        max_frames=args.max_frames,
    )
    if stats["num_frames"] < 3:
        raise RuntimeError("Too few frames decoded; check video path or max-frames.")

    run_prepare(
        yolo_jsonl,
        frames_jsonl,
        samples_jsonl,
        fps=float(stats["fps"]),
        width=int(stats["width"]),
        height=int(stats["height"]),
        min_confidence=float(args.conf),
        history=int(args.history),
        future=int(args.future),
        tracker_type=str(args.tracker_type),
        tracker_iou_threshold=float(args.tracker_iou_threshold),
        max_missed_frames=int(args.max_missed_frames),
        sort_second_stage_iou=float(args.sort_second_stage_iou),
        sort_high_confidence=float(args.sort_high_confidence),
        sort_max_center_distance=float(args.sort_max_center_distance),
        center_fallback_distance=float(args.center_fallback_distance),
        center_fallback_min_iou=float(args.center_fallback_min_iou),
        center_fallback_max_speed=float(args.center_fallback_max_speed),
        center_fallback_max_scale_ratio=float(args.center_fallback_max_scale_ratio),
        center_fallback_min_velocity_cosine=float(args.center_fallback_min_velocity_cosine),
        min_bbox_area_ratio=float(args.min_bbox_area_ratio),
        max_bbox_area_ratio=float(args.max_bbox_area_ratio),
        min_track_age=int(args.min_track_age),
        max_velocity_delta_norm=float(args.max_velocity_delta_norm),
    )

    motion_dt = round(1.0 / max(float(stats["fps"]), 1.0), 4)
    cfg_path = out_dir / "finetune_public_video.yaml"
    rel = samples_jsonl.relative_to(PROJECT_ROOT)
    samples_path_for_yaml = "./" + rel.as_posix()
    write_train_config(
        out_yaml=cfg_path,
        samples_path_str=samples_path_for_yaml,
        motion_dt=motion_dt,
        init_checkpoint=args.init_checkpoint.resolve() if args.init_checkpoint is not None else None,
        epochs=int(args.epochs),
        future_steps=int(args.future),
    )

    summary = {
        "type": "public_video_pipeline_done",
        "video": str(video_path),
        "yolo_jsonl": str(yolo_jsonl),
        "frames_jsonl": str(frames_jsonl),
        "samples_jsonl": str(samples_jsonl),
        "train_config": str(cfg_path),
        "stats": stats,
        "motion_dt": motion_dt,
        "history": int(args.history),
        "future": int(args.future),
        "tracker_type": str(args.tracker_type),
        "tracker_iou_threshold": float(args.tracker_iou_threshold),
        "max_missed_frames": int(args.max_missed_frames),
        "sort_like": {
            "second_stage_iou": float(args.sort_second_stage_iou),
            "high_confidence": float(args.sort_high_confidence),
            "max_center_distance": float(args.sort_max_center_distance),
        },
        "center_fallback": {
            "distance": float(args.center_fallback_distance),
            "min_iou": float(args.center_fallback_min_iou),
            "max_speed": float(args.center_fallback_max_speed),
            "max_scale_ratio": float(args.center_fallback_max_scale_ratio),
            "min_velocity_cosine": float(args.center_fallback_min_velocity_cosine),
        },
        "filters": {
            "min_confidence": float(args.conf),
            "min_bbox_area_ratio": float(args.min_bbox_area_ratio),
            "max_bbox_area_ratio": float(args.max_bbox_area_ratio),
            "min_track_age": int(args.min_track_age),
            "max_velocity_delta_norm": float(args.max_velocity_delta_norm),
        },
        "source_note": str(note_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.skip_train:
        return

    if args.init_checkpoint is not None and not args.init_checkpoint.is_file():
        raise FileNotFoundError(f"init checkpoint not found: {args.init_checkpoint}")

    train_cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "train_motion_predictor.py"),
        "--config",
        str(cfg_path),
    ]
    if args.init_checkpoint is not None:
        train_cmd.append("--reinit-schedule")
    train_cmd.extend(["--device", args.train_device])
    print(json.dumps({"type": "subprocess", "cmd": train_cmd}, ensure_ascii=False))
    subprocess.run(train_cmd, check=True, cwd=str(PROJECT_ROOT))


if __name__ == "__main__":
    main()
