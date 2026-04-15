from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.structures import DetectionObservation, FrameDetections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert rgbt_uav_detection outputs into motion-project JSONL.")
    parser.add_argument("--input", type=Path, required=True, help="Input JSON or JSONL file.")
    parser.add_argument("--output", type=Path, required=True, help="Output standardized frame JSONL.")
    parser.add_argument(
        "--input-format",
        choices=("auto", "latest_result", "callback", "session_state"),
        default="auto",
        help="Input payload format.",
    )
    parser.add_argument(
        "--class-mapping",
        type=Path,
        default=None,
        help="Optional class mapping JSON such as rgbt_uav_detection/class_mapping.json",
    )
    parser.add_argument("--default-fps", type=float, default=10.0, help="Used when callback payload lacks timestamps.")
    parser.add_argument("--default-width", type=int, default=640, help="Fallback image width.")
    parser.add_argument("--default-height", type=int, default=512, help="Fallback image height.")
    parser.add_argument("--default-model-version", type=str, default="rgbt_detector", help="Fallback model version.")
    parser.add_argument(
        "--point-box-size",
        type=float,
        default=8.0,
        help="Callback point annotations are expanded to a square bbox with this size.",
    )
    return parser.parse_args()


def load_payloads(path: Path) -> List[Dict]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON array in {path}")
        return [dict(item) for item in payload]
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(dict(json.loads(line)))
    return rows


def load_class_mapping(path: Path | None) -> Tuple[Dict[str, str], Dict[str, int]]:
    if path is None:
        return {}, {}
    with path.open("r", encoding="utf-8") as fp:
        raw = json.load(fp)
    id_to_name = {str(key): str(value) for key, value in raw.items()}
    name_to_id = {name: int(key) for key, name in id_to_name.items()}
    return id_to_name, name_to_id


def parse_task_id(task_id: str) -> tuple[str, int]:
    text = str(task_id or "")
    if ":" not in text:
        return text, 0
    session_id, frame_index = text.rsplit(":", 1)
    try:
        return session_id, int(frame_index)
    except ValueError:
        return session_id, 0


def detect_format(payload: Dict) -> str:
    if "latest_result" in payload or "latestResult" in payload:
        return "session_state"
    if "frameIndex" in payload or "frame_index" in payload:
        return "latest_result"
    if "boxes" in payload and "taskId" in payload:
        return "callback"
    return "latest_result"


def callback_box_to_detection(
    item: Dict,
    *,
    point_box_size: float,
    name_to_id: Dict[str, int],
) -> DetectionObservation:
    tag = str(item.get("tag", ""))
    score = float(item.get("score", 0.0))
    x1 = float(item.get("x1", 0.0))
    y1 = float(item.get("y1", 0.0))
    x2 = float(item.get("x2", x1))
    y2 = float(item.get("y2", y1))
    if x1 == x2 and y1 == y2:
        half = max(float(point_box_size), 1.0) * 0.5
        x1 -= half
        y1 -= half
        x2 += half
        y2 += half
    return DetectionObservation(
        bbox=[x1, y1, x2, y2],
        confidence=score,
        class_id=int(name_to_id.get(tag, -1)),
        class_name=tag,
    )


def convert_callback_payload(
    payload: Dict,
    *,
    default_fps: float,
    default_width: int,
    default_height: int,
    default_model_version: str,
    point_box_size: float,
    name_to_id: Dict[str, int],
) -> FrameDetections:
    session_id = str(payload.get("sessionId", ""))
    _, frame_index = parse_task_id(payload.get("taskId", ""))
    detections = [
        callback_box_to_detection(item, point_box_size=point_box_size, name_to_id=name_to_id)
        for item in payload.get("boxes", [])
    ]
    timestamp = frame_index / max(default_fps, 1e-6)
    return FrameDetections(
        session_id=session_id,
        frame_index=frame_index,
        frame_timestamp=timestamp,
        image_size=[default_width, default_height],
        model_version=str(payload.get("modelVersion", default_model_version)),
        source_type="stream",
        detections=detections,
        metadata={
            "input_format": "callback",
            "annotation_mode": payload.get("annotationMode", ""),
            "stream_key": payload.get("streamKey", ""),
            "model_latency_ms": payload.get("modelLatencyMs"),
        },
    )


def convert_latest_result_payload(payload: Dict) -> FrameDetections:
    return FrameDetections.from_dict(payload)


def convert_session_state_payload(payload: Dict) -> FrameDetections:
    latest = payload.get("latest_result", payload.get("latestResult"))
    if not isinstance(latest, dict):
        raise ValueError("session_state payload does not contain latest_result/latestResult")
    latest = dict(latest)
    latest.setdefault("sourceType", payload.get("source_type", payload.get("sourceType", "stream")))
    return convert_latest_result_payload(latest)


def convert_payloads(
    payloads: Iterable[Dict],
    *,
    input_format: str,
    default_fps: float,
    default_width: int,
    default_height: int,
    default_model_version: str,
    point_box_size: float,
    name_to_id: Dict[str, int],
) -> List[FrameDetections]:
    frames: List[FrameDetections] = []
    for payload in payloads:
        normalized_format = detect_format(payload) if input_format == "auto" else input_format
        if normalized_format == "callback":
            frame = convert_callback_payload(
                payload,
                default_fps=default_fps,
                default_width=default_width,
                default_height=default_height,
                default_model_version=default_model_version,
                point_box_size=point_box_size,
                name_to_id=name_to_id,
            )
        elif normalized_format == "session_state":
            frame = convert_session_state_payload(payload)
        else:
            frame = convert_latest_result_payload(payload)
        frames.append(frame)
    frames.sort(key=lambda item: (item.session_id, item.frame_index, item.frame_timestamp))
    return frames


def save_frames(path: Path, frames: List[FrameDetections]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for frame in frames:
            fp.write(json.dumps(frame.to_dict(), ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    _, name_to_id = load_class_mapping(args.class_mapping.resolve() if args.class_mapping else None)
    payloads = load_payloads(args.input.resolve())
    frames = convert_payloads(
        payloads,
        input_format=args.input_format,
        default_fps=args.default_fps,
        default_width=args.default_width,
        default_height=args.default_height,
        default_model_version=args.default_model_version,
        point_box_size=args.point_box_size,
        name_to_id=name_to_id,
    )
    save_frames(args.output.resolve(), frames)
    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output),
                "input_format": args.input_format,
                "num_frames": len(frames),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
