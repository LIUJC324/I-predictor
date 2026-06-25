#!/usr/bin/env python3
"""Render fixed diagnostic videos with CV, KITTI, and target-domain predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_model_effect_video import (  # noqa: E402
    TRACKABLE_CLASSES,
    apply_velocity_moving_average,
    bbox_area_ratio,
    build_frame_detections,
    encode_history_states,
    encode_quality_features,
    project_future_local_to_image,
    resolve_torch_device,
    spatial_tensor_from_frame_crop,
)
from src.prediction.models import build_motion_predictor  # noqa: E402
from src.tracking.tracker import build_track_manager  # noqa: E402


COLORS = {
    "history": (245, 245, 245),
    "cv": (255, 255, 0),
    "kitti_v2_current": (0, 165, 255),
    "target_domain_finetune": (80, 220, 80),
    "muted": (120, 120, 120),
}


def load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "diagnostic_set.yaml")
    p.add_argument("--clip", action="append", default=None, help="Render only this clip id; can be repeated.")
    p.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs" / "effect_videos" / "diagnostic_ab")
    p.add_argument("--max-frames", type=int, default=0, help="Override clip/default max frames; <=0 uses config.")
    p.add_argument("--device", type=str, default="auto", help="Model inference device.")
    p.add_argument("--detector-device", type=str, default=None, help="YOLO device override; defaults to config.")
    p.add_argument("--yolo-model", type=str, default=None, help="YOLO model override; defaults to config.")
    p.add_argument("--conf-thres", type=float, default=None, help="YOLO confidence override; defaults to config.")
    p.add_argument("--kitti-label", type=str, default="kitti_v2_current")
    p.add_argument("--target-label", type=str, default="target_domain_finetune")
    p.add_argument("--spatial-margin", type=float, default=0.18)
    p.add_argument("--agent-centric-local-scale", type=float, default=20.0)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def checkpoint_entry(cfg: Dict[str, Any], label: str) -> Dict[str, Any]:
    for item in cfg.get("checkpoints", []):
        if str(item.get("label")) == label:
            return dict(item)
    raise KeyError(f"checkpoint label not found in diagnostic config: {label}")


def load_model_bundle(torch: Any, entry: Dict[str, Any], device: Any) -> Dict[str, Any]:
    ckpt_path = resolve_project_path(entry["checkpoint"])
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    predictor = build_motion_predictor(model_cfg).to(device)
    predictor.load_state_dict(checkpoint["model_state_dict"])
    predictor.eval()
    return {
        "label": str(entry["label"]),
        "checkpoint": str(ckpt_path),
        "predictor": predictor,
        "model_cfg": model_cfg,
        "data_cfg": data_cfg,
        "agent_centric": bool(data_cfg.get("agent_centric", False)),
        "quality_feature_schema": str(data_cfg.get("quality_feature_schema", "legacy_v1")),
        "future_steps": int(model_cfg.get("future_steps", entry.get("future_steps", 5))),
        "spatial_size": int(data_cfg.get("spatial_size", 32)),
        "spatial_channels": int(model_cfg.get("spatial_channels", data_cfg.get("spatial_channels", 6))),
    }


def model_predict_points(
    *,
    torch: Any,
    bundle: Dict[str, Any],
    frame: np.ndarray,
    history: List[Any],
    device: Any,
    velocity_smooth: int,
    spatial_source: str,
    spatial_margin: float,
    agent_centric_local_scale: float,
) -> np.ndarray:
    history_states, ego_ref = encode_history_states(
        torch=torch,
        history=history,
        agent_centric=bool(bundle["agent_centric"]),
    )
    if velocity_smooth > 1:
        history_states = apply_velocity_moving_average(history_states, velocity_smooth, torch)
    history_states = history_states.to(device)
    last = history[-1]
    vx_smooth = float(history_states[0, -1, 2].item())
    vy_smooth = float(history_states[0, -1, 3].item())
    quality_features = encode_quality_features(
        torch=torch,
        last=last,
        velocity_xy=(vx_smooth, vy_smooth),
        schema=str(bundle["quality_feature_schema"]),
    ).to(device)
    if spatial_source == "crop":
        spatial_cpu = spatial_tensor_from_frame_crop(
            frame,
            list(last.bbox),
            int(bundle["spatial_channels"]),
            int(bundle["spatial_size"]),
            spatial_margin,
            torch,
        )
        spatial_tensor = spatial_cpu.unsqueeze(0).to(device)
    else:
        spatial_tensor = torch.zeros(
            (1, int(bundle["spatial_channels"]), int(bundle["spatial_size"]), int(bundle["spatial_size"])),
            dtype=torch.float32,
            device=device,
        )
    recent_error = torch.zeros((1, 4), dtype=torch.float32, device=device)
    output = bundle["predictor"](
        history_states=history_states,
        spatial_tensor=spatial_tensor,
        quality_features=quality_features,
        recent_error=recent_error,
    )
    pred_points = output.future_points[0].detach().float().cpu().numpy()
    pred_points = np.nan_to_num(pred_points, nan=0.0, posinf=0.0, neginf=0.0)
    if ego_ref is not None:
        rcx, rcy, rh = ego_ref
        pred_points = pred_points * float(agent_centric_local_scale)
        pred_points = project_future_local_to_image(pred_points, rcx, rcy, rh)
    return pred_points.astype(np.float32)


def draw_polyline(frame: np.ndarray, start_xy: tuple[int, int], points: Iterable[Iterable[float]], color: tuple[int, int, int], thickness: int) -> None:
    prev = start_xy
    for point in points:
        curr = (int(round(float(point[0]))), int(round(float(point[1]))))
        cv2.line(frame, prev, curr, color, thickness, cv2.LINE_AA)
        cv2.circle(frame, curr, 3, color, -1)
        prev = curr


def constant_velocity_points(last: Any, future_steps: int, dt: float) -> np.ndarray:
    points = []
    for step in range(1, int(future_steps) + 1):
        points.append(
            [
                float(last.center_x) + float(last.velocity_x) * dt * step,
                float(last.center_y) + float(last.velocity_y) * dt * step,
            ]
        )
    return np.asarray(points, dtype=np.float32)


def render_clip(
    *,
    torch: Any,
    detector: Any,
    models: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    defaults: Dict[str, Any],
    clip: Dict[str, Any],
    args: argparse.Namespace,
    device: Any,
) -> Dict[str, Any]:
    clip_id = str(clip["id"])
    video_path = resolve_project_path(clip["video"])
    if not video_path.is_file():
        return {"clip": clip_id, "status": "missing_video", "video": str(video_path)}

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / f"{clip_id}__diagnostic_ab.mp4"
    diagnostics_path = output_root / f"{clip_id}__diagnostic_ab.diagnostics.json"

    max_frames = int(args.max_frames) if int(args.max_frames) > 0 else int(clip.get("max_frames", defaults.get("max_frames", 450)))
    conf = float(args.conf_thres if args.conf_thres is not None else clip.get("confidence_threshold", defaults.get("confidence_threshold", 0.35)))
    min_bbox = float(clip.get("min_bbox_area_ratio", defaults.get("min_bbox_area_ratio", 0.0)))
    max_bbox = float(clip.get("max_bbox_area_ratio", defaults.get("max_bbox_area_ratio", 1.0)))
    min_track_age = int(clip.get("min_track_age", defaults.get("min_track_age", 1)))
    max_velocity_delta = float(clip.get("max_velocity_delta_norm", defaults.get("max_velocity_delta_norm", 0.0)))
    history_size = int(clip.get("history_size", defaults.get("history_size", 8)))
    future_steps = max(int(model["future_steps"]) for model in models)
    velocity_smooth = int(clip.get("velocity_smooth", defaults.get("velocity_smooth", 1)))
    spatial_source = str(clip.get("spatial_source", defaults.get("spatial_source", "crop")))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    input_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    out_fps = input_fps if input_fps > 1e-3 else 25.0
    time_fps = input_fps if input_fps > 1e-3 else out_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"failed to create output video: {output_path}")

    tracker_type = str(clip.get("tracker_type", clip.get("tracker", defaults.get("tracker_type", defaults.get("tracker", "simple_iou")))))
    tracker = build_track_manager(
        tracker_type=tracker_type,
        iou_threshold=float(clip.get("tracker_iou_threshold", defaults.get("tracker_iou_threshold", 0.3))),
        max_missed_frames=int(clip.get("max_missed_frames", defaults.get("max_missed_frames", 6))),
        max_history=max(history_size + future_steps, 32),
        second_stage_iou_threshold=float(clip.get("sort_second_stage_iou", defaults.get("sort_second_stage_iou", 0.15))),
        high_confidence_threshold=float(clip.get("sort_high_confidence", defaults.get("sort_high_confidence", 0.5))),
        max_center_distance=float(clip.get("sort_max_center_distance", defaults.get("sort_max_center_distance", 180.0))),
        center_fallback_distance=float(clip.get("center_fallback_distance", defaults.get("center_fallback_distance", 0.0))),
        center_fallback_min_iou=float(clip.get("center_fallback_min_iou", defaults.get("center_fallback_min_iou", 0.0))),
        center_fallback_max_speed=float(clip.get("center_fallback_max_speed", defaults.get("center_fallback_max_speed", 0.0))),
        center_fallback_max_scale_ratio=float(clip.get("center_fallback_max_scale_ratio", defaults.get("center_fallback_max_scale_ratio", 0.0))),
        center_fallback_min_velocity_cosine=float(clip.get("center_fallback_min_velocity_cosine", defaults.get("center_fallback_min_velocity_cosine", -1.0))),
    )
    diagnostics: Dict[str, Any] = {
        "clip": clip_id,
        "video": str(video_path),
        "output_video": str(output_path),
        "filters": {
            "tracker_type": tracker_type,
            "min_confidence": conf,
            "min_bbox_area_ratio": min_bbox,
            "max_bbox_area_ratio": max_bbox,
            "min_track_age": min_track_age,
            "max_velocity_delta_norm": max_velocity_delta,
        },
        "raw_trackable_detections": 0,
        "kept_detections": 0,
        "filtered_tiny_bbox": 0,
        "near_box_guard_hits": 0,
        "active_track_observations": 0,
        "drawn": {"cv": 0, **{str(model["label"]): 0 for model in models}},
        "skipped_predictions": {
            "history_too_short": 0,
            "track_too_young": 0,
            "large_bbox": 0,
            "velocity_jump": 0,
        },
    }
    unique_track_ids = set()
    track_max_age: Dict[int, float] = {}
    age_values: List[float] = []
    max_seen_bbox = 0.0

    rendered = 0
    dt = 1.0 / max(time_fps, 1e-6)
    with torch.no_grad():
        while rendered < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = rendered / max(time_fps, 1e-6)
            det_result = detector.predict(source=frame, conf=conf, device=args.detector_device, verbose=False)[0]
            rows = []
            for box in det_result.boxes:
                class_id = int(box.cls.item())
                class_name = str(det_result.names.get(class_id, str(class_id))).lower()
                if class_name not in TRACKABLE_CLASSES:
                    continue
                diagnostics["raw_trackable_detections"] += 1
                bbox = [float(v) for v in box.xyxy[0].tolist()]
                area_ratio = bbox_area_ratio(bbox, width, height)
                if area_ratio < min_bbox:
                    diagnostics["filtered_tiny_bbox"] += 1
                    continue
                if area_ratio > max_bbox:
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

            cv2.putText(frame, "history white | CV cyan | KITTI orange | target green", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, f"{clip_id} frame={rendered} tracks={len(active_tracks)}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            for track in active_tracks.values():
                history = track.recent_observations()
                if not history:
                    continue
                last = history[-1]
                quality = last.quality or {}
                track_age = float(quality.get("track_age", track.age))
                bbox_ratio = float(quality.get("bbox_area_ratio", bbox_area_ratio(last.bbox, width, height)))
                velocity_delta = float(quality.get("velocity_delta_norm", 0.0))
                unique_track_ids.add(int(track.track_id))
                track_max_age[int(track.track_id)] = max(track_max_age.get(int(track.track_id), 0.0), track_age)
                age_values.append(track_age)
                max_seen_bbox = max(max_seen_bbox, bbox_ratio)

                x1, y1, x2, y2 = [int(round(v)) for v in last.bbox]
                box_color = COLORS["muted"] if bbox_ratio > max_bbox else (200, 200, 200)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.putText(frame, f"{last.class_name}#{last.track_id}", (x1, max(14, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_color, 2)
                history_points = [
                    (int(round(float(obs.center_x))), int(round(float(obs.center_y))))
                    for obs in history[-history_size:]
                ]
                if len(history_points) >= 2:
                    cv2.polylines(frame, [np.asarray(history_points, dtype=np.int32)], False, COLORS["history"], 2, cv2.LINE_AA)

                if len(history) < history_size:
                    diagnostics["skipped_predictions"]["history_too_short"] += 1
                    continue
                if track_age < min_track_age:
                    diagnostics["skipped_predictions"]["track_too_young"] += 1
                    continue
                if bbox_ratio > max_bbox:
                    diagnostics["skipped_predictions"]["large_bbox"] += 1
                    continue
                if max_velocity_delta > 0 and velocity_delta > max_velocity_delta:
                    diagnostics["skipped_predictions"]["velocity_jump"] += 1
                    continue

                start_xy = (int(round(float(last.center_x))), int(round(float(last.center_y))))
                cv_points = constant_velocity_points(last, future_steps, dt)
                draw_polyline(frame, start_xy, cv_points, COLORS["cv"], 2)
                diagnostics["drawn"]["cv"] += 1
                input_history = history[-history_size:]
                for model in models:
                    points = model_predict_points(
                        torch=torch,
                        bundle=model,
                        frame=frame,
                        history=input_history,
                        device=device,
                        velocity_smooth=velocity_smooth,
                        spatial_source=spatial_source,
                        spatial_margin=float(args.spatial_margin),
                        agent_centric_local_scale=float(args.agent_centric_local_scale),
                    )
                    draw_polyline(frame, start_xy, points, COLORS.get(str(model["label"]), (0, 255, 0)), 2)
                    diagnostics["drawn"][str(model["label"])] += 1

            writer.write(frame)
            rendered += 1

    cap.release()
    writer.release()
    num_tracks = len(unique_track_ids)
    short_tracks = sum(1 for age in track_max_age.values() if age < min_track_age)
    diagnostics.update(
        {
            "status": "ok",
            "rendered_frames": rendered,
            "source_total_frames": total_frames,
            "input_fps_metadata": input_fps,
            "out_fps": out_fps,
            "time_fps_used": time_fps,
            "num_tracks": num_tracks,
            "short_track_ratio": 0.0 if num_tracks == 0 else short_tracks / num_tracks,
            "average_track_age": 0.0 if not age_values else sum(age_values) / len(age_values),
            "max_bbox_area_ratio": max_seen_bbox,
            "velocity_jump_count": int(diagnostics["skipped_predictions"]["velocity_jump"]),
            "models": [{"label": model["label"], "checkpoint": model["checkpoint"]} for model in models],
        }
    )
    diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "clip": clip_id,
        "status": "ok",
        "output_video": str(output_path),
        "diagnostics": str(diagnostics_path),
        "rendered_frames": rendered,
        "num_tracks": num_tracks,
    }


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config.resolve())
    defaults = dict(cfg.get("defaults") or {})
    selected = set(args.clip or [])
    clips = [clip for clip in cfg.get("clips", []) if not selected or str(clip.get("id")) in selected]
    if not clips:
        raise SystemExit("No clips selected.")

    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.detector_device is None:
        args.detector_device = str(defaults.get("detector_device", "cpu"))
    yolo_model = str(args.yolo_model or defaults.get("yolo_model", "yolo11n.pt"))

    planned = [
        {
            "clip": clip.get("id"),
            "video": str(resolve_project_path(clip["video"])),
            "output": str(args.output_root / f"{clip['id']}__diagnostic_ab.mp4"),
        }
        for clip in clips
    ]
    if args.dry_run:
        print(json.dumps({"dry_run": planned}, ensure_ascii=False, indent=2))
        return

    torch = __import__("torch")
    from ultralytics import YOLO

    device, device_note = resolve_torch_device(torch, args.device)
    model_entries = [
        checkpoint_entry(cfg, args.kitti_label),
        checkpoint_entry(cfg, args.target_label),
    ]
    models = [load_model_bundle(torch, entry, device) for entry in model_entries]
    detector = YOLO(yolo_model)

    command_log = args.output_root / "command_log.jsonl"
    command_log.write_text(
        json.dumps(
            {
                "type": "render_diagnostic_ab",
                "cmd": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                "config": str(args.config.resolve()),
                "device": str(device),
                "device_note": device_note,
                "detector_device": args.detector_device,
                "yolo_model": yolo_model,
                "clips": [str(clip.get("id")) for clip in clips],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    results = [
        render_clip(
            torch=torch,
            detector=detector,
            models=models,
            cfg=cfg,
            defaults=defaults,
            clip=clip,
            args=args,
            device=device,
        )
        for clip in clips
    ]
    summary = {
        "config": str(args.config.resolve()),
        "output_root": str(args.output_root),
        "device": str(device),
        "device_note": device_note,
        "detector_device": args.detector_device,
        "yolo_model": yolo_model,
        "results": results,
    }
    summary_path = args.output_root / "diagnostic_ab_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), "videos": [item.get("output_video") for item in results]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
