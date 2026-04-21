from __future__ import annotations

import argparse
import configparser
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.structures import DetectionObservation, FrameDetections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MOTChallenge GT labels into i-predictor frame JSONL format."
    )
    parser.add_argument(
        "--mot-root",
        type=Path,
        required=True,
        help="Root directory of extracted MOTChallenge data (e.g. .../MOT17).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSONL path in FrameDetections format.",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="train",
        help="Subset directory under MOT root (default: train).",
    )
    parser.add_argument(
        "--class-whitelist",
        type=str,
        default="1",
        help="Comma separated MOT GT class IDs to keep (default keeps pedestrian=1).",
    )
    parser.add_argument(
        "--min-visibility",
        type=float,
        default=0.0,
        help="Drop GT boxes with visibility lower than this threshold.",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.5,
        help="Drop GT boxes with confidence lower than this threshold.",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="mot17_gt",
        help="Model version written to output frame metadata.",
    )
    parser.add_argument(
        "--source-type",
        type=str,
        default="motchallenge_gt",
        help="Source type written to output frame metadata.",
    )
    return parser.parse_args()


def parse_class_whitelist(raw: str) -> List[int]:
    items: List[int] = []
    for token in str(raw).split(","):
        text = token.strip()
        if not text:
            continue
        items.append(int(text))
    return items


def parse_seqinfo(seqinfo_path: Path) -> Tuple[int, int, float]:
    cfg = configparser.ConfigParser()
    cfg.read(seqinfo_path, encoding="utf-8")
    width = int(cfg.get("Sequence", "imWidth", fallback="1920"))
    height = int(cfg.get("Sequence", "imHeight", fallback="1080"))
    fps = float(cfg.get("Sequence", "frameRate", fallback="30"))
    return width, height, fps


def load_gt_lines(gt_path: Path) -> List[List[str]]:
    rows: List[List[str]] = []
    with gt_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            text = line.strip()
            if not text:
                continue
            parts = [item.strip() for item in text.split(",")]
            if len(parts) < 9:
                continue
            rows.append(parts)
    return rows


def to_detection(
    row: List[str],
    allowed_classes: List[int],
    min_visibility: float,
    min_conf: float,
) -> Tuple[int, DetectionObservation] | None:
    frame_idx = int(float(row[0]))
    track_id = int(float(row[1]))
    x = float(row[2])
    y = float(row[3])
    w = float(row[4])
    h = float(row[5])
    conf = float(row[6])
    class_id = int(float(row[7]))
    visibility = float(row[8])

    if track_id <= 0:
        return None
    if class_id not in allowed_classes:
        return None
    if conf < min_conf:
        return None
    if visibility < min_visibility:
        return None

    detection = DetectionObservation(
        bbox=[x, y, x + w, y + h],
        confidence=conf,
        class_id=0,
        class_name="person",
        occlusion_score=max(0.0, min(1.0, 1.0 - visibility)),
        metadata={"gt_track_id": track_id, "mot_class_id": class_id, "visibility": visibility},
    )
    return frame_idx, detection


def convert_sequence(
    seq_dir: Path,
    allowed_classes: List[int],
    min_visibility: float,
    min_conf: float,
    model_version: str,
    source_type: str,
) -> List[FrameDetections]:
    seq_name = seq_dir.name
    gt_path = seq_dir / "gt" / "gt.txt"
    seqinfo_path = seq_dir / "seqinfo.ini"
    if not gt_path.exists():
        return []
    width, height, fps = parse_seqinfo(seqinfo_path) if seqinfo_path.exists() else (1920, 1080, 30.0)

    detections_by_frame: Dict[int, List[DetectionObservation]] = {}
    for row in load_gt_lines(gt_path):
        parsed = to_detection(
            row=row,
            allowed_classes=allowed_classes,
            min_visibility=min_visibility,
            min_conf=min_conf,
        )
        if parsed is None:
            continue
        frame_idx, detection = parsed
        detections_by_frame.setdefault(frame_idx, []).append(detection)

    frames: List[FrameDetections] = []
    for frame_idx in sorted(detections_by_frame):
        timestamp = max(0.0, (frame_idx - 1) / max(fps, 1e-6))
        frames.append(
            FrameDetections(
                session_id=seq_name,
                frame_index=frame_idx,
                frame_timestamp=timestamp,
                image_size=[width, height],
                model_version=model_version,
                source_type=source_type,
                detections=detections_by_frame[frame_idx],
                metadata={"fps": fps, "sequence": seq_name},
            )
        )
    return frames


def save_jsonl(path: Path, frames: List[FrameDetections]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for frame in frames:
            fp.write(json.dumps(frame.to_dict(), ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    subset_dir = args.mot_root.resolve() / args.subset
    if not subset_dir.exists():
        raise FileNotFoundError(f"Subset directory not found: {subset_dir}")

    allowed_classes = parse_class_whitelist(args.class_whitelist)
    all_frames: List[FrameDetections] = []
    for seq_dir in sorted(path for path in subset_dir.iterdir() if path.is_dir()):
        all_frames.extend(
            convert_sequence(
                seq_dir=seq_dir,
                allowed_classes=allowed_classes,
                min_visibility=float(args.min_visibility),
                min_conf=float(args.min_conf),
                model_version=str(args.model_version),
                source_type=str(args.source_type),
            )
        )

    all_frames.sort(key=lambda item: (item.session_id, item.frame_index))
    save_jsonl(args.output.resolve(), all_frames)
    print(
        json.dumps(
            {
                "mot_root": str(args.mot_root),
                "subset": args.subset,
                "output": str(args.output),
                "num_frames": len(all_frames),
                "num_sessions": len({frame.session_id for frame in all_frames}),
                "allowed_classes": allowed_classes,
                "min_visibility": args.min_visibility,
                "min_conf": args.min_conf,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
