from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate preview video from KITTI tracking labels.")
    parser.add_argument("--label-file", type=Path, required=True, help="Path to KITTI label_02 txt file.")
    parser.add_argument("--output", type=Path, required=True, help="Output preview video path (.mp4).")
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Optional image directory (e.g. image_02/0000). If not provided, render on blank canvas.",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Output FPS.")
    parser.add_argument("--width", type=int, default=1242, help="Canvas width for label-only preview.")
    parser.add_argument("--height", type=int, default=375, help="Canvas height for label-only preview.")
    parser.add_argument("--max-frames", type=int, default=300, help="Maximum frames to render.")
    parser.add_argument(
        "--classes",
        type=str,
        default="Pedestrian,Person_sitting,Cyclist,Car,Van,Truck,Tram",
        help="Comma-separated KITTI classes to include.",
    )
    return parser.parse_args()


def random_color(seed: int) -> Tuple[int, int, int]:
    rng = np.random.default_rng(seed)
    color = rng.integers(low=64, high=255, size=3, dtype=np.int32)
    return int(color[0]), int(color[1]), int(color[2])


def normalize_class_name(raw_name: str) -> str:
    if raw_name in {"Pedestrian", "Person_sitting", "Cyclist"}:
        return "person"
    if raw_name in {"Car", "Van", "Truck", "Tram"}:
        return "vehicle"
    return raw_name.lower()


def parse_kitti_labels(label_file: Path, allowed_classes: set[str]) -> Dict[int, List[Dict]]:
    frame_items: Dict[int, List[Dict]] = defaultdict(list)
    with label_file.open("r", encoding="utf-8") as fp:
        for line in fp:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            class_name = parts[2]
            if allowed_classes and class_name not in allowed_classes:
                continue
            frame_index = int(parts[0])
            track_id = int(parts[1])
            x1, y1, x2, y2 = map(float, parts[6:10])
            frame_items[frame_index].append(
                {
                    "track_id": track_id,
                    "raw_class": class_name,
                    "class_name": normalize_class_name(class_name),
                    "bbox": [x1, y1, x2, y2],
                }
            )
    return frame_items


def load_frame_background(
    frame_index: int,
    image_dir: Path | None,
    width: int,
    height: int,
) -> np.ndarray:
    if image_dir is not None:
        for suffix in (".png", ".jpg", ".jpeg"):
            path = image_dir / f"{frame_index:06d}{suffix}"
            if path.exists():
                image = cv2.imread(str(path))
                if image is not None:
                    return image
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 20)
    return canvas


def main() -> None:
    args = parse_args()
    allowed_classes = {token.strip() for token in args.classes.split(",") if token.strip()}
    frame_items = parse_kitti_labels(args.label_file.resolve(), allowed_classes=allowed_classes)
    if not frame_items:
        raise ValueError(f"No valid labels found in {args.label_file}")

    frame_indices = sorted(frame_items.keys())
    first_frame = frame_indices[0]
    last_frame = frame_indices[min(len(frame_indices) - 1, args.max_frames - 1)]
    render_frames = list(range(first_frame, last_frame + 1))

    first_canvas = load_frame_background(
        frame_index=render_frames[0],
        image_dir=args.image_dir.resolve() if args.image_dir else None,
        width=args.width,
        height=args.height,
    )
    out_width = int(first_canvas.shape[1])
    out_height = int(first_canvas.shape[0])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output.resolve()),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args.fps),
        (out_width, out_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {args.output}")

    track_trails: Dict[int, deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=25))
    try:
        for frame_index in render_frames:
            frame = load_frame_background(
                frame_index=frame_index,
                image_dir=args.image_dir.resolve() if args.image_dir else None,
                width=out_width,
                height=out_height,
            )
            detections = frame_items.get(frame_index, [])
            for det in detections:
                track_id = int(det["track_id"])
                x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
                color = random_color(seed=track_id + 31)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f'{det["class_name"]}#{track_id}'
                cv2.putText(frame, label, (x1, max(14, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                cx = int((x1 + x2) * 0.5)
                cy = int((y1 + y2) * 0.5)
                track_trails[track_id].append((cx, cy))
                points = list(track_trails[track_id])
                for idx in range(1, len(points)):
                    cv2.line(frame, points[idx - 1], points[idx], color, 1, cv2.LINE_AA)

            header = f"frame={frame_index} dets={len(detections)}"
            cv2.putText(frame, header, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()

    print(
        json.dumps(
            {
                "label_file": str(args.label_file),
                "output": str(args.output),
                "rendered_frames": len(render_frames),
                "frame_range": [first_frame, last_frame],
                "using_images": bool(args.image_dir),
                "resolution": [out_width, out_height],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
