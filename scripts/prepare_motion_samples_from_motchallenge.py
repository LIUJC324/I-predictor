from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_motion_prediction_dataset import build_samples, group_by_session, load_frames, save_samples
from scripts.convert_motchallenge_gt_to_frames_jsonl import convert_sequence, parse_class_whitelist, save_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-step pipeline: MOTChallenge GT -> frame JSONL -> motion sample JSONL."
    )
    parser.add_argument("--mot-root", type=Path, required=True, help="Root directory of extracted MOT data.")
    parser.add_argument("--subset", type=str, default="train", help="Subset directory under MOT root.")
    parser.add_argument("--frames-output", type=Path, required=True, help="Output standardized frame JSONL.")
    parser.add_argument("--samples-output", type=Path, required=True, help="Output motion sample JSONL.")
    parser.add_argument("--class-whitelist", type=str, default="1", help="Comma separated MOT GT classes to keep.")
    parser.add_argument("--min-visibility", type=float, default=0.0, help="Drop GT boxes below visibility threshold.")
    parser.add_argument("--min-conf", type=float, default=0.5, help="Drop GT boxes below confidence threshold.")
    parser.add_argument("--model-version", type=str, default="mot17_gt")
    parser.add_argument("--source-type", type=str, default="motchallenge_gt")
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--future", type=int, default=5)
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    parser.add_argument("--max-missed-frames", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subset_dir = args.mot_root.resolve() / args.subset
    if not subset_dir.exists():
        raise FileNotFoundError(f"Subset directory not found: {subset_dir}")

    allowed_classes = parse_class_whitelist(args.class_whitelist)
    frames = []
    for seq_dir in sorted(path for path in subset_dir.iterdir() if path.is_dir()):
        frames.extend(
            convert_sequence(
                seq_dir=seq_dir,
                allowed_classes=allowed_classes,
                min_visibility=float(args.min_visibility),
                min_conf=float(args.min_conf),
                model_version=str(args.model_version),
                source_type=str(args.source_type),
            )
        )

    frames.sort(key=lambda item: (item.session_id, item.frame_index))
    save_jsonl(args.frames_output.resolve(), frames)

    loaded_frames = load_frames(args.frames_output.resolve(), min_confidence=0.0)
    frames_by_session = group_by_session(loaded_frames)
    samples = build_samples(
        frames_by_session=frames_by_session,
        history_size=int(args.history),
        future_size=int(args.future),
        iou_threshold=float(args.iou_threshold),
        max_missed_frames=int(args.max_missed_frames),
    )
    save_samples(args.samples_output.resolve(), samples)
    print(
        json.dumps(
            {
                "mot_root": str(args.mot_root),
                "subset": args.subset,
                "frames_output": str(args.frames_output),
                "samples_output": str(args.samples_output),
                "num_frames": len(loaded_frames),
                "num_sessions": len(frames_by_session),
                "num_samples": len(samples),
                "history_size": args.history,
                "future_size": args.future,
                "allowed_classes": allowed_classes,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
