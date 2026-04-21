from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.structures import DetectionObservation, FrameDetections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert YOLO inference outputs into i-predictor frame JSONL format."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input JSON or JSONL file from YOLO pipeline.")
    parser.add_argument("--output", type=Path, required=True, help="Output standardized frame JSONL path.")
    parser.add_argument(
        "--mapping-config",
        type=Path,
        default=None,
        help="Optional JSON mapping config for custom YOLO output fields.",
    )
    parser.add_argument(
        "--class-mapping",
        type=Path,
        default=None,
        help="Optional JSON class mapping. Supports id->name or name->id.",
    )
    parser.add_argument("--default-session-id", type=str, default="session_0")
    parser.add_argument("--default-fps", type=float, default=10.0)
    parser.add_argument("--default-width", type=int, default=1280)
    parser.add_argument("--default-height", type=int, default=720)
    parser.add_argument("--default-model-version", type=str, default="yolo")
    parser.add_argument("--default-source-type", type=str, default="stream")
    parser.add_argument("--min-confidence", type=float, default=0.0)
    return parser.parse_args()


DEFAULT_MAPPING: Dict[str, Any] = {
    "record_type": "auto",
    "detections_path": ["detections", "boxes", "predictions", "results.detections", "results.boxes"],
    "bbox_format": "xyxy",
    "bbox_normalized": False,
    "frame": {
        "session_id": ["session_id", "sessionId", "video_id", "videoId", "sequence_id", "sequenceId"],
        "frame_index": ["frame_index", "frameIndex", "frame_id", "frameId", "image_id", "imageId"],
        "frame_timestamp": ["frame_timestamp", "frameTimestamp", "timestamp", "time"],
        "image_size": ["image_size", "imageSize"],
        "image_width": ["image_width", "imageWidth", "width", "img_width"],
        "image_height": ["image_height", "imageHeight", "height", "img_height"],
        "model_version": ["model_version", "modelVersion", "detector", "model"],
        "source_type": ["source_type", "sourceType"],
    },
    "detection": {
        "bbox": ["bbox", "box", "xyxy", "xywh"],
        "bbox_format": ["bbox_format", "box_format"],
        "bbox_normalized": ["bbox_normalized", "normalized"],
        "confidence": ["confidence", "conf", "score"],
        "class_id": ["class_id", "classId", "cls", "category_id"],
        "class_name": ["class_name", "className", "name", "label", "category_name"],
        "x1": ["x1", "xmin", "left"],
        "y1": ["y1", "ymin", "top"],
        "x2": ["x2", "xmax", "right"],
        "y2": ["y2", "ymax", "bottom"],
        "x": ["x", "cx", "center_x"],
        "y": ["y", "cy", "center_y"],
        "w": ["w", "width"],
        "h": ["h", "height"],
        "rgb_brightness": ["rgb_brightness", "brightness"],
        "thermal_contrast": ["thermal_contrast"],
        "occlusion_score": ["occlusion_score", "occlusion"],
        "angle": ["angle", "yaw"],
    },
}


def load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON array in {path}")
        return [dict(item) for item in payload]
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        row = line.strip()
        if not row:
            continue
        rows.append(dict(json.loads(row)))
    return rows


def load_mapping(path: Path | None) -> Dict[str, Any]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("mapping-config must be a JSON object")
    return payload


def merge_mapping(base: Dict[str, Any], custom: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(base)
    for key, value in custom.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_mapping(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def as_path_list(spec: Any) -> List[str]:
    if spec is None:
        return []
    if isinstance(spec, str):
        return [spec]
    if isinstance(spec, Sequence):
        return [str(item) for item in spec if item is not None]
    return [str(spec)]


def get_by_path(payload: Any, path: str) -> Any:
    if path == "":
        return payload
    current = payload
    for part in path.split("."):
        token = part.strip()
        if token == "":
            continue
        if isinstance(current, dict):
            if token not in current:
                return None
            current = current[token]
            continue
        if isinstance(current, list):
            try:
                index = int(token)
            except ValueError:
                return None
            if index < 0 or index >= len(current):
                return None
            current = current[index]
            continue
        return None
    return current


def resolve(payload: Dict[str, Any], spec: Any, default: Any = None) -> Any:
    for path in as_path_list(spec):
        value = get_by_path(payload, path)
        if value is not None:
            return value
    return default


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return int(default)
    if isinstance(value, str):
        digits = "".join(ch for ch in value if ch.isdigit())
        if digits:
            return int(digits)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def load_class_mapping(path: Path | None) -> Tuple[Dict[int, str], Dict[str, int]]:
    if path is None:
        return {}, {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("class-mapping must be a JSON object")
    id_to_name: Dict[int, str] = {}
    name_to_id: Dict[str, int] = {}
    for key, value in payload.items():
        key_text = str(key)
        value_text = str(value)
        if key_text.lstrip("-").isdigit():
            class_id = int(key_text)
            id_to_name[class_id] = value_text
            name_to_id[value_text] = class_id
        elif value_text.lstrip("-").isdigit():
            class_id = int(value_text)
            name_to_id[key_text] = class_id
            id_to_name[class_id] = key_text
    return id_to_name, name_to_id


def normalize_bbox(x1: float, y1: float, x2: float, y2: float, width: int, height: int, normalized: bool) -> List[float]:
    if normalized and width > 0 and height > 0:
        return [x1 * width, y1 * height, x2 * width, y2 * height]
    return [x1, y1, x2, y2]


def bbox_from_sequence(values: Sequence[Any], bbox_format: str) -> List[float]:
    if len(values) < 4:
        raise ValueError("bbox list must contain at least 4 values")
    x1 = safe_float(values[0])
    y1 = safe_float(values[1])
    x2 = safe_float(values[2])
    y2 = safe_float(values[3])
    normalized_format = bbox_format.lower()
    if normalized_format in {"xyxy", "tlbr"}:
        return [x1, y1, x2, y2]
    if normalized_format in {"xywh", "tlwh"}:
        return [x1, y1, x1 + x2, y1 + y2]
    if normalized_format in {"cxcywh", "center"}:
        return [x1 - x2 * 0.5, y1 - y2 * 0.5, x1 + x2 * 0.5, y1 + y2 * 0.5]
    return [x1, y1, x2, y2]


def extract_bbox(
    item: Dict[str, Any],
    det_mapping: Dict[str, Any],
    default_bbox_format: str,
    default_bbox_normalized: bool,
    image_width: int,
    image_height: int,
) -> List[float]:
    bbox_value = resolve(item, det_mapping.get("bbox"))
    bbox_format = str(resolve(item, det_mapping.get("bbox_format"), default_bbox_format))
    bbox_normalized = bool(resolve(item, det_mapping.get("bbox_normalized"), default_bbox_normalized))

    if isinstance(bbox_value, dict):
        if all(key in bbox_value for key in ("x1", "y1", "x2", "y2")):
            bbox = [
                safe_float(bbox_value.get("x1")),
                safe_float(bbox_value.get("y1")),
                safe_float(bbox_value.get("x2")),
                safe_float(bbox_value.get("y2")),
            ]
        elif all(key in bbox_value for key in ("x", "y", "w", "h")):
            bbox = bbox_from_sequence(
                [bbox_value.get("x"), bbox_value.get("y"), bbox_value.get("w"), bbox_value.get("h")],
                bbox_format,
            )
        else:
            bbox = [0.0, 0.0, 0.0, 0.0]
    elif isinstance(bbox_value, Sequence) and not isinstance(bbox_value, (str, bytes)):
        bbox = bbox_from_sequence(bbox_value, bbox_format=bbox_format)
    else:
        x1 = resolve(item, det_mapping.get("x1"))
        y1 = resolve(item, det_mapping.get("y1"))
        x2 = resolve(item, det_mapping.get("x2"))
        y2 = resolve(item, det_mapping.get("y2"))
        if x1 is not None and y1 is not None and x2 is not None and y2 is not None:
            bbox = [safe_float(x1), safe_float(y1), safe_float(x2), safe_float(y2)]
        else:
            x = resolve(item, det_mapping.get("x"))
            y = resolve(item, det_mapping.get("y"))
            w = resolve(item, det_mapping.get("w"))
            h = resolve(item, det_mapping.get("h"))
            bbox = bbox_from_sequence([x, y, w, h], bbox_format=bbox_format)
    return normalize_bbox(
        x1=safe_float(bbox[0]),
        y1=safe_float(bbox[1]),
        x2=safe_float(bbox[2]),
        y2=safe_float(bbox[3]),
        width=image_width,
        height=image_height,
        normalized=bbox_normalized,
    )


def frame_index_from_value(value: Any, fallback_index: int) -> int:
    if value is None:
        return fallback_index
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    if isinstance(value, str):
        digits = "".join(ch for ch in value if ch.isdigit())
        if digits:
            return int(digits)
    return safe_int(value, fallback_index)


def parse_image_size(frame_payload: Dict[str, Any], frame_mapping: Dict[str, Any], default_width: int, default_height: int) -> Tuple[int, int]:
    image_size = resolve(frame_payload, frame_mapping.get("image_size"))
    if isinstance(image_size, Sequence) and not isinstance(image_size, (str, bytes)) and len(image_size) >= 2:
        return safe_int(image_size[0], default_width), safe_int(image_size[1], default_height)
    width = safe_int(resolve(frame_payload, frame_mapping.get("image_width"), default_width), default_width)
    height = safe_int(resolve(frame_payload, frame_mapping.get("image_height"), default_height), default_height)
    return width, height


def extract_detection_observation(
    raw_item: Dict[str, Any],
    det_mapping: Dict[str, Any],
    id_to_name: Dict[int, str],
    name_to_id: Dict[str, int],
    min_confidence: float,
    image_width: int,
    image_height: int,
    default_bbox_format: str,
    default_bbox_normalized: bool,
) -> DetectionObservation | None:
    confidence = safe_float(resolve(raw_item, det_mapping.get("confidence"), 1.0), 1.0)
    if confidence < min_confidence:
        return None
    class_id_value = resolve(raw_item, det_mapping.get("class_id"), -1)
    class_name_value = resolve(raw_item, det_mapping.get("class_name"))
    class_id = safe_int(class_id_value, -1)
    class_name = "" if class_name_value is None else str(class_name_value)

    if class_id < 0 and class_name in name_to_id:
        class_id = int(name_to_id[class_name])
    if not class_name and class_id in id_to_name:
        class_name = str(id_to_name[class_id])
    if not class_name and class_id >= 0:
        class_name = f"class_{class_id}"

    bbox = extract_bbox(
        item=raw_item,
        det_mapping=det_mapping,
        default_bbox_format=default_bbox_format,
        default_bbox_normalized=default_bbox_normalized,
        image_width=image_width,
        image_height=image_height,
    )

    return DetectionObservation(
        bbox=bbox,
        confidence=confidence,
        class_id=class_id,
        class_name=class_name,
        rgb_brightness=resolve(raw_item, det_mapping.get("rgb_brightness")),
        thermal_contrast=resolve(raw_item, det_mapping.get("thermal_contrast")),
        occlusion_score=resolve(raw_item, det_mapping.get("occlusion_score")),
        angle=safe_float(resolve(raw_item, det_mapping.get("angle"), 0.0)),
    )


def ensure_detection_rows(raw_value: Any) -> List[Dict[str, Any]]:
    if isinstance(raw_value, list):
        return [dict(item) for item in raw_value if isinstance(item, dict)]
    if isinstance(raw_value, dict):
        for candidate in ("detections", "boxes", "predictions"):
            nested = raw_value.get(candidate)
            if isinstance(nested, list):
                return [dict(item) for item in nested if isinstance(item, dict)]
    return []


def infer_record_type(rows: List[Dict[str, Any]], mapping: Dict[str, Any]) -> str:
    configured = str(mapping.get("record_type", "auto")).lower()
    if configured in {"per_frame", "per_detection"}:
        return configured
    detections_path = mapping.get("detections_path", [])
    if not rows:
        return "per_frame"
    first = rows[0]
    detections = resolve(first, detections_path)
    if isinstance(detections, list):
        return "per_frame"
    has_bbox = any(key in first for key in ("bbox", "box", "xyxy", "x1"))
    return "per_detection" if has_bbox else "per_frame"


def convert_per_frame_rows(
    rows: List[Dict[str, Any]],
    mapping: Dict[str, Any],
    id_to_name: Dict[int, str],
    name_to_id: Dict[str, int],
    args: argparse.Namespace,
) -> List[FrameDetections]:
    frames: List[FrameDetections] = []
    frame_mapping = mapping.get("frame", {})
    det_mapping = mapping.get("detection", {})
    detections_path = mapping.get("detections_path", [])
    default_bbox_format = str(mapping.get("bbox_format", "xyxy"))
    default_bbox_normalized = bool(mapping.get("bbox_normalized", False))

    for row_index, row in enumerate(rows):
        session_id = str(resolve(row, frame_mapping.get("session_id"), args.default_session_id))
        frame_index = frame_index_from_value(resolve(row, frame_mapping.get("frame_index")), fallback_index=row_index)
        frame_timestamp = safe_float(
            resolve(row, frame_mapping.get("frame_timestamp"), frame_index / max(args.default_fps, 1e-6)),
            frame_index / max(args.default_fps, 1e-6),
        )
        image_width, image_height = parse_image_size(
            frame_payload=row,
            frame_mapping=frame_mapping,
            default_width=args.default_width,
            default_height=args.default_height,
        )
        model_version = str(resolve(row, frame_mapping.get("model_version"), args.default_model_version))
        source_type = str(resolve(row, frame_mapping.get("source_type"), args.default_source_type))

        raw_detections = ensure_detection_rows(resolve(row, detections_path))
        detections: List[DetectionObservation] = []
        for raw_item in raw_detections:
            converted = extract_detection_observation(
                raw_item=raw_item,
                det_mapping=det_mapping,
                id_to_name=id_to_name,
                name_to_id=name_to_id,
                min_confidence=args.min_confidence,
                image_width=image_width,
                image_height=image_height,
                default_bbox_format=default_bbox_format,
                default_bbox_normalized=default_bbox_normalized,
            )
            if converted is not None:
                detections.append(converted)

        frames.append(
            FrameDetections(
                session_id=session_id,
                frame_index=frame_index,
                frame_timestamp=frame_timestamp,
                image_size=[image_width, image_height],
                model_version=model_version,
                source_type=source_type,
                detections=detections,
                metadata={"input_format": "yolo_per_frame"},
            )
        )
    return frames


def convert_per_detection_rows(
    rows: List[Dict[str, Any]],
    mapping: Dict[str, Any],
    id_to_name: Dict[int, str],
    name_to_id: Dict[str, int],
    args: argparse.Namespace,
) -> List[FrameDetections]:
    frame_mapping = mapping.get("frame", {})
    det_mapping = mapping.get("detection", {})
    default_bbox_format = str(mapping.get("bbox_format", "xyxy"))
    default_bbox_normalized = bool(mapping.get("bbox_normalized", False))

    grouped_rows: Dict[Tuple[str, int, float, int, int, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row_index, row in enumerate(rows):
        session_id = str(resolve(row, frame_mapping.get("session_id"), args.default_session_id))
        frame_index = frame_index_from_value(resolve(row, frame_mapping.get("frame_index")), fallback_index=row_index)
        frame_timestamp = safe_float(
            resolve(row, frame_mapping.get("frame_timestamp"), frame_index / max(args.default_fps, 1e-6)),
            frame_index / max(args.default_fps, 1e-6),
        )
        image_width, image_height = parse_image_size(
            frame_payload=row,
            frame_mapping=frame_mapping,
            default_width=args.default_width,
            default_height=args.default_height,
        )
        model_version = str(resolve(row, frame_mapping.get("model_version"), args.default_model_version))
        source_type = str(resolve(row, frame_mapping.get("source_type"), args.default_source_type))
        key = (session_id, frame_index, frame_timestamp, image_width, image_height, model_version, source_type)
        grouped_rows[key].append(row)

    frames: List[FrameDetections] = []
    for key, frame_rows in grouped_rows.items():
        session_id, frame_index, frame_timestamp, image_width, image_height, model_version, source_type = key
        detections: List[DetectionObservation] = []
        for raw_item in frame_rows:
            converted = extract_detection_observation(
                raw_item=raw_item,
                det_mapping=det_mapping,
                id_to_name=id_to_name,
                name_to_id=name_to_id,
                min_confidence=args.min_confidence,
                image_width=image_width,
                image_height=image_height,
                default_bbox_format=default_bbox_format,
                default_bbox_normalized=default_bbox_normalized,
            )
            if converted is not None:
                detections.append(converted)
        frames.append(
            FrameDetections(
                session_id=session_id,
                frame_index=frame_index,
                frame_timestamp=frame_timestamp,
                image_size=[image_width, image_height],
                model_version=model_version,
                source_type=source_type,
                detections=detections,
                metadata={"input_format": "yolo_per_detection"},
            )
        )
    return frames


def save_frames(path: Path, frames: Iterable[FrameDetections]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for frame in frames:
            fp.write(json.dumps(frame.to_dict(), ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    rows = load_json_or_jsonl(args.input.resolve())
    custom_mapping = load_mapping(args.mapping_config.resolve() if args.mapping_config else None)
    mapping = merge_mapping(DEFAULT_MAPPING, custom_mapping)
    id_to_name, name_to_id = load_class_mapping(args.class_mapping.resolve() if args.class_mapping else None)
    record_type = infer_record_type(rows, mapping)

    if record_type == "per_detection":
        frames = convert_per_detection_rows(rows, mapping, id_to_name, name_to_id, args)
    else:
        frames = convert_per_frame_rows(rows, mapping, id_to_name, name_to_id, args)

    frames.sort(key=lambda item: (item.session_id, item.frame_index, item.frame_timestamp))
    save_frames(args.output.resolve(), frames)
    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output),
                "record_type": record_type,
                "num_rows": len(rows),
                "num_frames": len(frames),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
