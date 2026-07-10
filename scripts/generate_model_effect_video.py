from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
YOLO_CONFIG_DIR = PROJECT_ROOT / "outputs" / "runtime" / "ultralytics"
YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))

from src.data.structures import DetectionObservation, FrameDetections, TrackObservation
from src.prediction.models import build_motion_predictor
from src.tracking.tracker import build_track_manager


# 与训练/评测产物一致：成片默认落在 outputs/ 下（整目录通常 .gitignore）
EFFECT_VIDEOS_DIR = PROJECT_ROOT / "outputs" / "effect_videos"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render i-predictor trajectory effects on a raw traffic video. "
            "Default output: outputs/effect_videos/<input_stem>__<checkpoint_parent_dir>.mp4. "
            "Prefer real-time / normal-speed footage (avoid timelapse or 'fast motion' stock clips): "
            "targets need enough consecutive frames to fill --history-size before polylines appear."
        ),
    )
    parser.add_argument("--video", type=Path, required=True, help="Input video path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output mp4 path. If omitted, writes under outputs/effect_videos/ as <video_stem>__<run_dir>.mp4.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "train_runs" / "run_20260415_195147" / "best.pt",
        help="Path to trained i-predictor checkpoint.",
    )
    parser.add_argument("--yolo-model", type=str, default="yolo11n.pt", help="Ultralytics YOLO model.")
    parser.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda/cuda:0.")
    parser.add_argument(
        "--detector-device",
        type=str,
        default="cpu",
        help="YOLO inference device (cpu/cuda/cuda:0). Use cpu when torchvision CUDA ops are unavailable.",
    )
    parser.add_argument("--conf-thres", type=float, default=0.35, help="YOLO confidence threshold.")
    parser.add_argument("--min-bbox-area-ratio", type=float, default=0.00002, help="Drop detections smaller than this frame-area ratio.")
    parser.add_argument("--max-bbox-area-ratio", type=float, default=0.18, help="Do not draw predictions for boxes larger than this frame-area ratio.")
    parser.add_argument("--min-track-age-for-pred", type=int, default=8, help="Minimum track age before drawing prediction lines.")
    parser.add_argument(
        "--max-velocity-delta-norm",
        type=float,
        default=2500.0,
        help="Do not draw predictions when the last velocity jump exceeds this px/s threshold; <=0 disables.",
    )
    parser.add_argument("--tracker-type", choices=("simple_iou", "sort_like", "byte_track"), default="simple_iou", help="Tracker backend.")
    parser.add_argument("--tracker-iou-thres", type=float, default=0.25, help="Tracker association IoU threshold.")
    parser.add_argument("--sort-second-stage-iou", type=float, default=0.15, help="Low-confidence second-stage IoU for sort_like tracker.")
    parser.add_argument("--sort-high-confidence", type=float, default=0.5, help="High-confidence threshold for sort_like matching.")
    parser.add_argument("--sort-max-center-distance", type=float, default=180.0, help="Max predicted-center distance for sort_like matching.")
    parser.add_argument("--center-fallback-distance", type=float, default=0.0, help="Optional simple_iou center-distance fallback; <=0 disables.")
    parser.add_argument("--center-fallback-min-iou", type=float, default=0.0, help="Minimum IoU required before simple_iou center fallback may match.")
    parser.add_argument("--center-fallback-max-speed", type=float, default=0.0, help="Max fallback center speed in px/s; <=0 disables.")
    parser.add_argument("--center-fallback-max-scale-ratio", type=float, default=0.0, help="Max fallback bbox width/height ratio change; <=0 disables.")
    parser.add_argument("--center-fallback-min-velocity-cosine", type=float, default=-1.0, help="Minimum cosine between previous and fallback velocity; <-1 disables.")
    parser.add_argument("--history-size", type=int, default=8, help="History length for predictor input.")
    parser.add_argument("--max-frames", type=int, default=600, help="Maximum frames to render.")
    parser.add_argument("--out-fps", type=float, default=0.0, help="Output FPS (<=0 means use input FPS, or 25 if unknown).")
    parser.add_argument(
        "--time-base",
        choices=("source", "output"),
        default="source",
        help=(
            "How per-frame timestamps advance for the tracker: "
            "'source' uses input video FPS (recommended, matches consecutive cap.read frames); "
            "'output' uses rendered/out_fps (legacy, can desync if metadata FPS is wrong)."
        ),
    )
    parser.add_argument(
        "--spatial-source",
        choices=("zeros", "crop"),
        default="crop",
        help="Spatial branch input: zeros matches many JSONL placeholders; crop builds a patch from the frame.",
    )
    parser.add_argument(
        "--spatial-margin",
        type=float,
        default=0.18,
        help="Expand bbox by this fraction of box size before cropping (crop mode only).",
    )
    parser.add_argument(
        "--velocity-smooth",
        type=int,
        default=3,
        help="Moving-average window for (vx,vy) in history before forward; 1 disables.",
    )
    parser.add_argument(
        "--agent-centric-local-scale",
        type=float,
        default=20.0,
        help="When checkpoint data.agent_centric is true: scale ego-frame pred (meters) before mapping to pixels so overlays are visible (tune per scene / resolution).",
    )
    parser.add_argument(
        "--diagnostics-output",
        type=Path,
        default=None,
        help="Optional JSON diagnostics path. Default is output path with .diagnostics.json suffix.",
    )
    return parser.parse_args()


TRACKABLE_CLASSES = {"person", "car", "truck", "bus", "motorcycle", "bicycle"}


def resolve_torch_device(torch, requested: str) -> Tuple[object, str]:
    normalized = requested.lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0"), "auto->cuda:0"
        return torch.device("cpu"), "auto->cpu"
    if normalized.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(requested), f"manual->{requested}"
        return torch.device("cpu"), f"manual->{requested} (fallback cpu)"
    return torch.device("cpu"), f"manual->{requested}"


def color_for_track(track_id: int) -> Tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 97 + 13)
    color = rng.integers(low=40, high=255, size=3, dtype=np.int32)
    return int(color[0]), int(color[1]), int(color[2])


def bbox_area_ratio(bbox: List[float], width: int, height: int) -> float:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return area / max(1.0, float(width) * float(height))


def _track_observation_to_row_dict(obs: TrackObservation) -> Dict:
    q = obs.quality or {}
    return {
        "center_x": float(obs.center_x),
        "center_y": float(obs.center_y),
        "velocity_x": float(obs.velocity_x),
        "velocity_y": float(obs.velocity_y),
        "width": float(obs.width),
        "height": float(obs.height),
        "angle": float(obs.angle),
        "confidence": float(obs.confidence),
        "quality": dict(q),
    }


def encode_history_states(
    torch, history: List[TrackObservation], *, agent_centric: bool
) -> Tuple[object, Optional[Tuple[float, float, float]]]:
    """Build [1,T,10] tensor. If agent_centric (same as training), also return (ref_cx, ref_cy, ref_h) for mapping preds back to image."""
    if not agent_centric:
        rows = []
        for item in history:
            quality = item.quality or {}
            rows.append(
                [
                    float(item.center_x),
                    float(item.center_y),
                    float(item.velocity_x),
                    float(item.velocity_y),
                    float(item.width),
                    float(item.height),
                    float(item.angle),
                    float(item.confidence),
                    float(quality.get("modality_quality", 0.0)),
                    float(quality.get("occlusion_score", 0.0)),
                ]
            )
        return torch.tensor(rows, dtype=torch.float32).unsqueeze(0), None

    from src.prediction.dataset import _agent_centric_history_future

    last = history[-1]
    ref = (float(last.center_x), float(last.center_y), float(last.angle))
    dicts = [_track_observation_to_row_dict(o) for o in history]
    transformed, _ = _agent_centric_history_future(dicts, [])
    rows = []
    for d in transformed:
        q = d.get("quality", {})
        rows.append(
            [
                float(d["center_x"]),
                float(d["center_y"]),
                float(d["velocity_x"]),
                float(d["velocity_y"]),
                float(d["width"]),
                float(d["height"]),
                float(d["angle"]),
                float(d["confidence"]),
                float(q.get("modality_quality", 0.0)),
                float(q.get("occlusion_score", 0.0)),
            ]
        )
    return torch.tensor(rows, dtype=torch.float32).unsqueeze(0), ref


def project_future_local_to_image(
    pred_xy: np.ndarray,
    ref_cx: float,
    ref_cy: float,
    ref_h: float,
) -> np.ndarray:
    """Map model future points from last-frame ego (meters) to image coordinates (inverse of dataset ego transform)."""
    c, s = math.cos(ref_h), math.sin(ref_h)
    out = np.empty_like(pred_xy, dtype=np.float64)
    for i in range(pred_xy.shape[0]):
        lx, ly = float(pred_xy[i, 0]), float(pred_xy[i, 1])
        dx = c * lx - s * ly
        dy = s * lx + c * ly
        out[i, 0] = ref_cx + dx
        out[i, 1] = ref_cy + dy
    return out.astype(np.float32)


def encode_quality_features(
    torch,
    last: TrackObservation,
    velocity_xy: Tuple[float, float] | None = None,
    schema: str = "legacy_v1",
) -> object:
    quality = last.quality or {}
    vx, vy = velocity_xy if velocity_xy is not None else (float(last.velocity_x), float(last.velocity_y))
    speed_norm = (vx**2 + vy**2) ** 0.5
    normalized = (schema or "legacy_v1").strip().lower()
    if normalized == "legacy_v1":
        rows = [
            float(quality.get("confidence", last.confidence)),
            float(quality.get("rgb_brightness", 0.0)),
            float(quality.get("thermal_contrast", 0.0)),
            float(quality.get("occlusion_score", 0.0)),
            float(quality.get("modality_quality", 0.0)),
            float(speed_norm),
        ]
    elif normalized == "diagnostic_v2":
        rows = [
            float(quality.get("confidence", last.confidence)),
            float(quality.get("occlusion_score", 0.0)),
            float(quality.get("track_age_norm", 0.0)),
            float(quality.get("track_miss_streak_ratio", 0.0)),
            float(quality.get("crowding_overlap", 0.0)),
            float(quality.get("velocity_smoothness", 1.0 / (1.0 + speed_norm))),
        ]
    else:
        raise ValueError(f"Unknown quality_feature_schema={schema!r}")
    return torch.tensor(rows, dtype=torch.float32).unsqueeze(0)


def apply_velocity_moving_average(states: object, window: int, torch) -> object:
    """Smooth velocity channels (indices 2,3) along time for more stable online predictions."""
    if window <= 1:
        return states
    t = int(states.shape[1])
    if t <= 1:
        return states
    w = min(int(window), t)
    out = states.clone()
    for i in range(t):
        start = max(0, i - w + 1)
        seg = states[0, start : i + 1, 2:4]
        mean_v = seg.mean(dim=0)
        out[0, i, 2] = mean_v[0]
        out[0, i, 3] = mean_v[1]
    return out


def spatial_tensor_from_frame_crop(
    frame_bgr: np.ndarray,
    bbox: List[float],
    spatial_channels: int,
    spatial_size: int,
    margin: float,
    torch,
) -> object:
    """Build (C,H,W) tensor: BGR [0,1] + Sobel gradients, resized to spatial_size."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    pad_w = bw * float(margin)
    pad_h = bh * float(margin)
    ax1 = int(np.floor(max(0.0, x1 - pad_w)))
    ay1 = int(np.floor(max(0.0, y1 - pad_h)))
    ax2 = int(np.ceil(min(float(w), x2 + pad_w)))
    ay2 = int(np.ceil(min(float(h), y2 + pad_h)))
    if ax2 <= ax1 + 1 or ay2 <= ay1 + 1:
        return torch.zeros(spatial_channels, spatial_size, spatial_size, dtype=torch.float32)
    patch = frame_bgr[ay1:ay2, ax1:ax2]
    if patch.size == 0:
        return torch.zeros(spatial_channels, spatial_size, spatial_size, dtype=torch.float32)
    patch = cv2.resize(patch, (spatial_size, spatial_size), interpolation=cv2.INTER_LINEAR)
    bgr = patch.astype(np.float32) * (1.0 / 255.0)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(gx * gx + gy * gy + 1e-8).astype(np.float32)
    gmax = float(gm.max()) + 1e-8
    gx_n = np.clip(gx / gmax * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    gy_n = np.clip(gy / gmax * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    gm_n = np.clip(gm / gmax, 0.0, 1.0).astype(np.float32)
    planes = [bgr[..., 0], bgr[..., 1], bgr[..., 2], gx_n, gy_n, gm_n]
    if spatial_channels <= len(planes):
        stacked = np.stack(planes[:spatial_channels], axis=0)
    else:
        extra = spatial_channels - len(planes)
        stacked = np.stack(planes + [gm_n] * extra, axis=0)
    return torch.from_numpy(stacked.copy())


def build_frame_detections(frame_idx: int, timestamp: float, width: int, height: int, rows: Iterable[Dict]) -> FrameDetections:
    detections: List[DetectionObservation] = []
    for row in rows:
        detections.append(
            DetectionObservation(
                bbox=row["bbox"],
                confidence=float(row["confidence"]),
                class_id=int(row["class_id"]),
                class_name=str(row["class_name"]),
            )
        )
    return FrameDetections(
        session_id="preview_video",
        frame_index=frame_idx,
        frame_timestamp=timestamp,
        image_size=[width, height],
        model_version="yolo",
        source_type="video",
        detections=detections,
    )


def main() -> None:
    args = parse_args()
    torch = __import__("torch")
    from ultralytics import YOLO

    args.video = args.video.resolve()
    args.checkpoint = args.checkpoint.resolve()
    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if args.output is None:
        EFFECT_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_tag = args.checkpoint.parent.name
        vid_tag = args.video.stem
        if vid_tag.lower() == "source" and args.video.parent.name:
            vid_tag = args.video.parent.name
        args.output = EFFECT_VIDEOS_DIR / f"{vid_tag}__{ckpt_tag}.mp4"
    else:
        args.output = args.output.resolve()
    if args.diagnostics_output is None:
        args.diagnostics_output = args.output.with_suffix(".diagnostics.json")
    else:
        args.diagnostics_output = args.diagnostics_output.resolve()

    device, device_note = resolve_torch_device(torch, args.device)
    checkpoint = torch.load(args.checkpoint.resolve(), map_location="cpu", weights_only=False)
    cfg = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    agent_centric = bool(data_cfg.get("agent_centric", False))
    quality_feature_schema = str(data_cfg.get("quality_feature_schema", "legacy_v1"))
    future_steps = int(model_cfg.get("future_steps", 5))
    spatial_size = int(data_cfg.get("spatial_size", 32))
    spatial_channels = int(model_cfg.get("spatial_channels", data_cfg.get("spatial_channels", 6)))

    predictor = build_motion_predictor(model_cfg).to(device)
    predictor.load_state_dict(checkpoint["model_state_dict"])
    predictor.eval()

    detector = YOLO(args.yolo_model)
    tracker = build_track_manager(
        tracker_type=args.tracker_type,
        iou_threshold=args.tracker_iou_thres,
        max_missed_frames=8,
        max_history=max(args.history_size + future_steps, 32),
        second_stage_iou_threshold=args.sort_second_stage_iou,
        high_confidence_threshold=args.sort_high_confidence,
        max_center_distance=args.sort_max_center_distance,
        center_fallback_distance=args.center_fallback_distance,
        center_fallback_min_iou=args.center_fallback_min_iou,
        center_fallback_max_speed=args.center_fallback_max_speed,
        center_fallback_max_scale_ratio=args.center_fallback_max_scale_ratio,
        center_fallback_min_velocity_cosine=args.center_fallback_min_velocity_cosine,
    )

    cap = cv2.VideoCapture(str(args.video.resolve()))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    input_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    out_fps = float(args.out_fps) if float(args.out_fps) > 0 else (input_fps if input_fps > 1e-3 else 25.0)
    # Physical time between consecutive decoded frames (for velocity / tracker consistency).
    time_fps = out_fps if args.time_base == "output" else (input_fps if input_fps > 1e-3 else out_fps)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output.resolve()),
        cv2.VideoWriter_fourcc(*"mp4v"),
        out_fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create output video: {args.output}")

    rendered = 0
    unique_track_ids = set()
    track_max_age: Dict[int, float] = {}
    track_age_values: List[float] = []
    max_seen_bbox_area_ratio = 0.0
    diagnostics = {
        "input_video": str(args.video),
        "output_video": str(args.output),
        "checkpoint": str(args.checkpoint),
        "filters": {
            "min_confidence": float(args.conf_thres),
            "min_bbox_area_ratio": float(args.min_bbox_area_ratio),
            "max_bbox_area_ratio": float(args.max_bbox_area_ratio),
            "min_track_age_for_pred": int(args.min_track_age_for_pred),
            "max_velocity_delta_norm": float(args.max_velocity_delta_norm),
        },
        "raw_trackable_detections": 0,
        "kept_detections": 0,
        "filtered_tiny_bbox": 0,
        "near_box_guard_hits": 0,
        "active_track_observations": 0,
        "drawn_predictions": 0,
        "skipped_predictions": {
            "history_too_short": 0,
            "track_too_young": 0,
            "large_bbox": 0,
            "velocity_jump": 0,
        },
    }
    with torch.no_grad():
        while rendered < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = rendered / max(time_fps, 1e-6)

            det_result = detector.predict(
                source=frame,
                conf=args.conf_thres,
                device=args.detector_device,
                verbose=False,
            )[0]
            rows = []
            for box in det_result.boxes:
                class_id = int(box.cls.item())
                class_name = str(det_result.names.get(class_id, str(class_id))).lower()
                if class_name not in TRACKABLE_CLASSES:
                    continue
                diagnostics["raw_trackable_detections"] += 1
                bbox = [float(v) for v in box.xyxy[0].tolist()]
                area_ratio = bbox_area_ratio(bbox, width, height)
                if area_ratio < float(args.min_bbox_area_ratio):
                    diagnostics["filtered_tiny_bbox"] += 1
                    continue
                if area_ratio > float(args.max_bbox_area_ratio):
                    diagnostics["near_box_guard_hits"] += 1
                rows.append(
                    {
                        "bbox": bbox,
                        "confidence": float(box.conf.item()),
                        "class_id": class_id,
                        "class_name": class_name,
                    }
                )
            diagnostics["kept_detections"] += len(rows)

            frame_det = build_frame_detections(
                frame_idx=rendered,
                timestamp=timestamp,
                width=width,
                height=height,
                rows=rows,
            )
            tracker.update(frame_det)

            active_tracks = tracker.active_tracks()
            diagnostics["active_track_observations"] += len(active_tracks)
            for track in active_tracks.values():
                history = track.recent_observations()
                if not history:
                    continue
                last_observation = history[-1]
                last_quality = last_observation.quality or {}
                bbox_ratio = float(last_quality.get("bbox_area_ratio", bbox_area_ratio(last_observation.bbox, width, height)))
                track_age = float(last_quality.get("track_age", track.age))
                velocity_delta_norm = float(last_quality.get("velocity_delta_norm", 0.0))
                unique_track_ids.add(int(track.track_id))
                track_max_age[int(track.track_id)] = max(track_max_age.get(int(track.track_id), 0.0), track_age)
                track_age_values.append(track_age)
                max_seen_bbox_area_ratio = max(max_seen_bbox_area_ratio, bbox_ratio)

                color = color_for_track(last_observation.track_id)
                x1, y1, x2, y2 = [int(round(v)) for v in last_observation.bbox]
                muted = bbox_ratio > float(args.max_bbox_area_ratio)
                draw_color = (120, 120, 120) if muted else color
                cv2.rectangle(frame, (x1, y1), (x2, y2), draw_color, 2)
                cv2.putText(
                    frame,
                    f"{last_observation.class_name}#{last_observation.track_id}",
                    (x1, max(14, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    draw_color,
                    2,
                )
                history_points = [
                    (int(round(float(obs.center_x))), int(round(float(obs.center_y))))
                    for obs in history[-args.history_size :]
                ]
                if len(history_points) >= 2:
                    cv2.polylines(frame, [np.array(history_points, dtype=np.int32)], False, (230, 230, 230), 2, cv2.LINE_AA)

                if len(history) < args.history_size:
                    diagnostics["skipped_predictions"]["history_too_short"] += 1
                    continue
                if track_age < int(args.min_track_age_for_pred):
                    diagnostics["skipped_predictions"]["track_too_young"] += 1
                    continue
                if bbox_ratio > float(args.max_bbox_area_ratio):
                    diagnostics["skipped_predictions"]["large_bbox"] += 1
                    continue
                if args.max_velocity_delta_norm > 0 and velocity_delta_norm > float(args.max_velocity_delta_norm):
                    diagnostics["skipped_predictions"]["velocity_jump"] += 1
                    continue
                input_history = history[-args.history_size:]
                history_states, ego_ref = encode_history_states(
                    torch=torch, history=input_history, agent_centric=agent_centric
                )
                if args.velocity_smooth > 1:
                    history_states = apply_velocity_moving_average(history_states, args.velocity_smooth, torch)
                history_states = history_states.to(device)
                last = input_history[-1]
                vx_smooth = float(history_states[0, -1, 2].item())
                vy_smooth = float(history_states[0, -1, 3].item())
                quality_features = encode_quality_features(
                    torch=torch,
                    last=last,
                    velocity_xy=(vx_smooth, vy_smooth),
                    schema=quality_feature_schema,
                ).to(device)
                if args.spatial_source == "crop":
                    spatial_cpu = spatial_tensor_from_frame_crop(
                        frame,
                        list(last.bbox),
                        spatial_channels,
                        spatial_size,
                        args.spatial_margin,
                        torch,
                    )
                    spatial_tensor = spatial_cpu.unsqueeze(0).to(device)
                else:
                    spatial_tensor = torch.zeros(
                        (1, spatial_channels, spatial_size, spatial_size),
                        dtype=torch.float32,
                        device=device,
                    )
                recent_error = torch.zeros((1, 4), dtype=torch.float32, device=device)

                use_amp = device.type == "cuda" and args.spatial_source == "zeros"
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        output = predictor(
                            history_states=history_states,
                            spatial_tensor=spatial_tensor,
                            quality_features=quality_features,
                            recent_error=recent_error,
                        )
                else:
                    output = predictor(
                        history_states=history_states,
                        spatial_tensor=spatial_tensor,
                        quality_features=quality_features,
                        recent_error=recent_error,
                    )

                pred_points = output.future_points[0].detach().float().cpu().numpy()
                pred_points = np.nan_to_num(pred_points, nan=0.0, posinf=0.0, neginf=0.0)
                if ego_ref is not None:
                    rcx, rcy, rh = ego_ref
                    pred_points = pred_points * float(args.agent_centric_local_scale)
                    pred_points = project_future_local_to_image(pred_points, rcx, rcy, rh)

                prev = (int(round(last.center_x)), int(round(last.center_y)))
                for point in pred_points:
                    curr = (int(round(float(point[0]))), int(round(float(point[1]))))
                    cv2.line(frame, prev, curr, color, 2, cv2.LINE_AA)
                    cv2.circle(frame, curr, 3, color, -1)
                    prev = curr
                diagnostics["drawn_predictions"] += 1

            cv2.putText(
                frame,
                f"frame={rendered} tracks={len(tracker.active_tracks())} device={device}",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            writer.write(frame)
            rendered += 1

    cap.release()
    writer.release()
    num_tracks = len(unique_track_ids)
    short_tracks = sum(1 for age in track_max_age.values() if age < int(args.min_track_age_for_pred))
    diagnostics.update(
        {
            "rendered_frames": rendered,
            "source_total_frames": total_frames,
            "input_fps_metadata": input_fps,
            "out_fps": out_fps,
            "time_base": str(args.time_base),
            "time_fps_used": time_fps,
            "device": str(device),
            "device_note": device_note,
            "spatial_source": str(args.spatial_source),
            "tracker_type": str(args.tracker_type),
            "velocity_smooth": int(args.velocity_smooth),
            "num_tracks": num_tracks,
            "short_track_ratio": 0.0 if num_tracks == 0 else short_tracks / num_tracks,
            "average_track_age": 0.0 if not track_age_values else sum(track_age_values) / len(track_age_values),
            "max_bbox_area_ratio": max_seen_bbox_area_ratio,
            "velocity_jump_count": int(diagnostics["skipped_predictions"]["velocity_jump"]),
        }
    )
    args.diagnostics_output.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics_output.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_video": str(args.output), "diagnostics": str(args.diagnostics_output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
