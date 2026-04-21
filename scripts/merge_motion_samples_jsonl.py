#!/usr/bin/env python3
"""Merge multiple motion sample JSONL files (one JSON object per line) into one trainable file."""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, nargs="+", required=True, help="Input motion_samples.jsonl paths.")
    p.add_argument("--output", type=Path, required=True, help="Merged output JSONL.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with args.output.open("w", encoding="utf-8") as out:
        for path in args.inputs:
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                out.write(line + "\n")
                total += 1
    print(f"merged_lines={total} output={args.output}")


if __name__ == "__main__":
    main()
