"""Convert full AV2 Motion Forecasting parquet release(s) to motion JSONL (50 history + 60 future by default).

Looks for default extract layouts next to this repo:
  datasets/raw/av2_motion_forecasting/val_extract/val
  datasets/raw/av2_motion_forecasting/train_extract/train

Examples:
  py -3 scripts/convert_av2_full_release_to_jsonl.py --split val
  py -3 scripts/convert_av2_full_release_to_jsonl.py --split train
  py -3 scripts/convert_av2_full_release_to_jsonl.py --split both
  py -3 scripts/convert_av2_full_release_to_jsonl.py --split val --val-root D:/data/val --val-output ./out.jsonl
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FORECASTING = PROJECT_ROOT / "datasets" / "raw" / "av2_motion_forecasting"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Full AV2 motion parquet -> motion JSONL.")
    p.add_argument("--split", choices=("val", "train", "both"), default="val")
    p.add_argument(
        "--val-root",
        type=Path,
        default=DEFAULT_FORECASTING / "val_extract" / "val",
        help="Root containing scenario subdirs with *.parquet (default: repo val_extract/val).",
    )
    p.add_argument(
        "--val-output",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "motion_samples" / "av2_motion_val.jsonl",
    )
    p.add_argument(
        "--train-root",
        type=Path,
        default=DEFAULT_FORECASTING / "train_extract" / "train",
    )
    p.add_argument(
        "--train-output",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "motion_samples" / "av2_motion_train.jsonl",
    )
    p.add_argument("--history", type=int, default=50)
    p.add_argument("--future", type=int, default=60)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands only, do not run convert.",
    )
    return p.parse_args()


def run_convert(py: str, av2_root: Path, output: Path, history: int, future: int, *, dry_run: bool) -> None:
    if not av2_root.is_dir():
        raise FileNotFoundError(f"Missing directory: {av2_root}")
    conv = PROJECT_ROOT / "scripts" / "convert_av2_motion_forecasting_to_motion_jsonl.py"
    cmd = [
        py,
        str(conv),
        "--av2-root",
        str(av2_root.resolve()),
        "--output",
        str(output.resolve()),
        "--history",
        str(int(history)),
        "--future",
        str(int(future)),
    ]
    print("+ " + " ".join(cmd), flush=True)
    if dry_run:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def main() -> None:
    args = parse_args()
    py = sys.executable
    if args.split in ("val", "both"):
        run_convert(py, args.val_root, args.val_output, args.history, args.future, dry_run=args.dry_run)
    if args.split in ("train", "both"):
        run_convert(py, args.train_root, args.train_output, args.history, args.future, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
