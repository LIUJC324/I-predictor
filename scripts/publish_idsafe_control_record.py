#!/usr/bin/env python3
"""Publish an idsafe control record to its internally fixed target."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction.idsafe_control_plane import publish_pack_comparison_index


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind",
        required=True,
        choices=("pack-comparison-index",),
        help="Fixed control-plane publication kind.",
    )
    parser.add_argument("--source", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = _parse_args(argv)
    if args.kind != "pack-comparison-index":
        raise ValueError("unsupported publication kind")
    target = publish_pack_comparison_index(args.source, project_root=PROJECT_ROOT)
    print(target)
    return target


if __name__ == "__main__":
    main()
