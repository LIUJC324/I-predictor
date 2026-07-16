from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_motion_prediction_dataset import build_samples, group_by_session, load_frames, save_samples
from scripts.convert_rgbt_results_to_motion_jsonl import convert_payloads, save_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--no-publish-latest", action="store_true")
    return parser.parse_args()


def resolve_output_dir(
    *,
    run_id: str | None,
    output_root: Path | None,
    no_publish_latest: bool,
    legacy_output_dir: Path | None = None,
) -> Path:
    if bool(run_id) != bool(output_root):
        raise ValueError("--run-id and --output-root must be paired")
    if run_id:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id) is None:
            raise ValueError("run_id must be one portable path component")
        if not no_publish_latest:
            raise ValueError("formal smoke requires --no-publish-latest")
        return (output_root.resolve() / run_id / "smoke")
    if no_publish_latest:
        raise ValueError("--no-publish-latest requires paired formal run arguments")
    return (legacy_output_dir or PROJECT_ROOT / "outputs" / "smoke_tests").resolve()


def make_latest_result_payloads() -> list[dict]:
    return [
        {
            "sessionId": "smoke_latest",
            "sourceType": "stream",
            "frameIndex": 0,
            "frameTimestamp": 0.0,
            "detections": [{"bbox": [10, 10, 30, 30], "confidence": 0.91, "class_id": 0, "class_name": "car"}],
            "imageSize": [640, 512],
            "modelVersion": "rgbt_v1",
        },
        {
            "sessionId": "smoke_latest",
            "sourceType": "stream",
            "frameIndex": 1,
            "frameTimestamp": 0.1,
            "detections": [{"bbox": [14, 10, 34, 30], "confidence": 0.92, "class_id": 0, "class_name": "car"}],
            "imageSize": [640, 512],
            "modelVersion": "rgbt_v1",
        },
        {
            "sessionId": "smoke_latest",
            "sourceType": "stream",
            "frameIndex": 2,
            "frameTimestamp": 0.2,
            "detections": [{"bbox": [18, 10, 38, 30], "confidence": 0.93, "class_id": 0, "class_name": "car"}],
            "imageSize": [640, 512],
            "modelVersion": "rgbt_v1",
        },
    ]


def make_callback_payloads() -> list[dict]:
    return [
        {
            "taskId": "smoke_callback:0",
            "sessionId": "smoke_callback",
            "streamKey": "demo",
            "annotationMode": "point",
            "boxes": [{"tag": "car", "score": 0.88, "x1": 100, "y1": 100, "x2": 100, "y2": 100}],
            "modelLatencyMs": 45,
            "error": "",
        },
        {
            "taskId": "smoke_callback:1",
            "sessionId": "smoke_callback",
            "streamKey": "demo",
            "annotationMode": "point",
            "boxes": [{"tag": "car", "score": 0.89, "x1": 104, "y1": 100, "x2": 104, "y2": 100}],
            "modelLatencyMs": 46,
            "error": "",
        },
        {
            "taskId": "smoke_callback:2",
            "sessionId": "smoke_callback",
            "streamKey": "demo",
            "annotationMode": "point",
            "boxes": [{"tag": "car", "score": 0.90, "x1": 109, "y1": 100, "x2": 109, "y2": 100}],
            "modelLatencyMs": 47,
            "error": "",
        },
    ]


def try_model_forward(samples_path: Path) -> dict:
    try:
        import torch
    except ImportError:
        return {"attempted": False, "reason": "torch_not_installed"}

    from src.prediction.dataset import MotionPredictionDataset
    from src.prediction.models import build_motion_predictor

    dataset = MotionPredictionDataset(sample_path=samples_path)
    item = dataset[0]
    model_cfg = {
        "architecture": "transformer_fusion",
        "state_dim": int(item["history_states"].shape[-1]),
        "quality_dim": int(item["quality_features"].shape[-1]),
        "error_dim": int(item["recent_error"].shape[-1]),
        "hidden_dim": 128,
        "future_steps": int(item["target_points"].shape[0]),
        "spatial_channels": int(item["spatial_tensor"].shape[0]),
        "transformer_layers": 2,
        "transformer_heads": 8,
        "transformer_ff_dim": 512,
        "dropout": 0.0,
        "max_history_len": 32,
    }
    model = build_motion_predictor(model_cfg)
    model.eval()
    with torch.no_grad():
        output = model(
            history_states=item["history_states"].unsqueeze(0),
            spatial_tensor=item["spatial_tensor"].unsqueeze(0),
            quality_features=item["quality_features"].unsqueeze(0),
            recent_error=item["recent_error"].unsqueeze(0),
        )
    return {
        "attempted": True,
        "future_points_shape": list(output.future_points.shape),
        "future_velocities_shape": list(output.future_velocities.shape),
        "uncertainty_shape": list(output.uncertainty.shape),
    }


def run_smoke(output_dir: Path, *, run_id: str | None = None) -> dict:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=run_id is None)

    latest_frames = convert_payloads(
        make_latest_result_payloads(),
        input_format="latest_result",
        default_fps=10.0,
        default_width=640,
        default_height=512,
        default_model_version="rgbt_detector",
        point_box_size=8.0,
        name_to_id={},
    )
    latest_frames_path = output_dir / ("frames.jsonl" if run_id else "latest_frames.jsonl")
    save_frames(latest_frames_path, latest_frames)

    callback_frames = convert_payloads(
        make_callback_payloads(),
        input_format="callback",
        default_fps=10.0,
        default_width=640,
        default_height=512,
        default_model_version="rgbt_detector",
        point_box_size=8.0,
        name_to_id={"car": 0},
    )
    callback_frames_path = output_dir / "callback_frames.jsonl"
    save_frames(callback_frames_path, callback_frames)

    loaded_frames = load_frames(latest_frames_path, min_confidence=0.0)
    frames_by_session = group_by_session(loaded_frames)
    samples = build_samples(
        frames_by_session=frames_by_session,
        history_size=2,
        future_size=1,
        iou_threshold=0.3,
        max_missed_frames=6,
    )
    sort_like_samples = build_samples(
        frames_by_session=frames_by_session,
        history_size=2,
        future_size=1,
        iou_threshold=0.3,
        max_missed_frames=6,
        tracker_type="sort_like",
    )
    byte_track_samples = build_samples(
        frames_by_session=frames_by_session,
        history_size=2,
        future_size=1,
        iou_threshold=0.3,
        max_missed_frames=6,
        tracker_type="byte_track",
    )
    samples_path = output_dir / "motion_samples.jsonl"
    save_samples(samples_path, samples)

    summary = {
        "status": "pass",
        "run_id": run_id,
        "latest_result_frames": len(latest_frames),
        "callback_frames": len(callback_frames),
        "motion_samples": len(samples),
        "sort_like_motion_samples": len(sort_like_samples),
        "byte_track_motion_samples": len(byte_track_samples),
        "sample_preview": samples[0].to_dict() if samples else None,
        "model_forward": try_model_forward(samples_path),
        "artifacts": {
            "latest_frames": str(latest_frames_path),
            "callback_frames": str(callback_frames_path),
            "motion_samples": str(samples_path),
        },
    }
    summary_path = output_dir / "smoke_test_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary_path": str(summary_path), **summary}


def main() -> None:
    args = parse_args()
    output_dir = resolve_output_dir(
        run_id=args.run_id,
        output_root=args.output_root,
        no_publish_latest=args.no_publish_latest,
    )
    summary = run_smoke(output_dir, run_id=args.run_id)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
