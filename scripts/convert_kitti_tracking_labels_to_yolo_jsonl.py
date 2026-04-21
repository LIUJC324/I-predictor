from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List


CLASS_MAPPING: Dict[str, tuple[int, str]] = {
    "Pedestrian": (0, "person"),
    "Person_sitting": (0, "person"),
    "Cyclist": (0, "person"),
    "Car": (1, "vehicle"),
    "Van": (1, "vehicle"),
    "Truck": (1, "vehicle"),
    "Tram": (1, "vehicle"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert KITTI tracking label_02 files to YOLO-style per-detection JSONL."
    )
    parser.add_argument(
        "--label-dir",
        type=Path,
        required=True,
        help="Directory containing KITTI tracking label_02 txt files.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path.")
    parser.add_argument("--fps", type=float, default=10.0, help="Default KITTI tracking frame rate.")
    parser.add_argument("--width", type=int, default=1242, help="Default frame width.")
    parser.add_argument("--height", type=int, default=375, help="Default frame height.")
    parser.add_argument(
        "--sequences",
        type=str,
        default="",
        help="Optional comma-separated sequence ids, e.g. 0000,0001,0002. Empty means all.",
    )
    return parser.parse_args()


def iter_label_files(label_dir: Path, selected: set[str]) -> Iterable[Path]:
    for path in sorted(label_dir.glob("*.txt")):
        seq = path.stem
        if selected and seq not in selected:
            continue
        yield path


def convert_file(path: Path, fps: float, width: int, height: int) -> List[Dict]:
    seq = path.stem
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            frame_index = int(parts[0])
            track_id = int(parts[1])
            raw_class = parts[2]
            if raw_class not in CLASS_MAPPING:
                continue
            class_id, class_name = CLASS_MAPPING[raw_class]
            x1, y1, x2, y2 = (float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9]))
            rows.append(
                {
                    "session_id": seq,
                    "frame_index": frame_index,
                    "frame_timestamp": frame_index / max(fps, 1e-6),
                    "width": width,
                    "height": height,
                    "model": "kitti_tracking_gt",
                    "source_type": "dataset",
                    "xyxy": [x1, y1, x2, y2],
                    "conf": 1.0,
                    "cls": class_id,
                    "name": class_name,
                    "track_id": track_id,
                    "raw_class": raw_class,
                }
            )
    return rows


def main() -> None:
    args = parse_args()
    selected = {token.strip() for token in args.sequences.split(",") if token.strip()}
    label_files = list(iter_label_files(args.label_dir.resolve(), selected=selected))
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    total_sequences = 0
    with output_path.open("w", encoding="utf-8") as out:
        for file_path in label_files:
            sequence_rows = convert_file(file_path, fps=args.fps, width=args.width, height=args.height)
            if not sequence_rows:
                continue
            total_sequences += 1
            total_rows += len(sequence_rows)
            for row in sequence_rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "label_dir": str(args.label_dir),
                "output": str(output_path),
                "num_sequences": total_sequences,
                "num_rows": total_rows,
                "selected_sequences": sorted(selected) if selected else "all",
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
