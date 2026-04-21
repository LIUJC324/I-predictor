from __future__ import annotations

"""
Convert Argoverse 2 Motion Forecasting scenario parquet files into i-predictor motion JSONL.

AV2 单智能体评测常用窗口（与社区实现一致，可按算力改小）：
  --history 50 --future 60   # 5s 历史 + 6s 未来 @10Hz；须与训练配置 model 输入长度、future_steps 一致。
仓库历史默认 --history 8 --future 5 为轻量试跑；正式对齐请显式传入 50/60 并重转 JSONL。

Expected parquet layout matches av2-api serialization (see av2.datasets.motion_forecasting.scenario_serialization):
  columns include: scenario_id, focal_track_id, city, track_id, observed, timestep,
  position_x, position_y, heading, velocity_x, velocity_y, object_type, object_category,
  start_timestamp, end_timestamp, num_timestamps, ...

Install: pip install pandas pyarrow

Typical data layout after unpacking train.tar:
  <root>/  **/*.parquet   (one scenario per file, or nested dirs — we glob recursively)

Usage:
  py -3 scripts/convert_av2_motion_forecasting_to_motion_jsonl.py \\
      --av2-root ./datasets/raw/av2_motion_forecasting/train \\
      --output ./datasets/motion_samples/av2_train_samples.jsonl
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.structures import MotionPredictionSample, TrackObservation


def stable_track_id(track_id: Any) -> int:
    s = str(track_id)
    if s.isdigit():
        return int(s) % (2**31 - 1)
    h = hashlib.md5(s.encode("utf-8")).hexdigest()
    return int(h[:12], 16) % (2**31 - 1)


def object_type_to_size(object_type: str) -> Tuple[float, float]:
    t = str(object_type).lower()
    if t in {"pedestrian"}:
        return 0.6, 0.6
    if t in {"cyclist", "motorcyclist", "riderless_bicycle"}:
        return 1.0, 2.0
    if t in {"bus"}:
        return 2.6, 12.0
    if t in {"vehicle"}:
        return 2.0, 4.5
    return 1.5, 4.0


def aabb_from_center_heading(cx: float, cy: float, heading: float, width: float, height: float) -> List[float]:
    """Axis-aligned box approximating extent (width ~ lateral, height ~ longitudinal in heading)."""
    import math

    c, s = math.cos(heading), math.sin(heading)
    dx = abs(c) * height * 0.5 + abs(s) * width * 0.5
    dy = abs(s) * height * 0.5 + abs(c) * width * 0.5
    return [float(cx - dx), float(cy - dy), float(cx + dx), float(cy + dy)]


def class_id_for_type(object_type: str) -> int:
    t = str(object_type).lower()
    mapping = {
        "vehicle": 1,
        "pedestrian": 2,
        "cyclist": 3,
        "motorcyclist": 4,
        "bus": 5,
        "static": 6,
        "background": 7,
        "construction": 8,
        "riderless_bicycle": 9,
        "unknown": 0,
    }
    return int(mapping.get(t, 0))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AV2 motion forecasting parquet -> motion sample JSONL.")
    p.add_argument("--av2-root", type=Path, required=True, help="Root folder containing scenario *.parquet files.")
    p.add_argument("--output", type=Path, required=True, help="Output JSONL path.")
    p.add_argument("--history", type=int, default=8, help="History length (must match training config).")
    p.add_argument("--future", type=int, default=5, help="Future length (must match model future_steps).")
    p.add_argument(
        "--min-categories",
        type=str,
        default="2,3",
        help="Comma-separated object_category values to keep (TrackCategory enum ints). "
        "Default 2,3 = SCORED_TRACK, FOCAL_TRACK.",
    )
    p.add_argument("--max-files", type=int, default=None, help="Optional cap on number of parquet files (debug).")
    p.add_argument(
        "--skip-static-types",
        action="store_true",
        default=True,
        help="Skip object_type static/background/construction (default: on).",
    )
    return p.parse_args()


def load_parquet_paths(root: Path) -> List[Path]:
    paths = sorted(root.rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No .parquet files under {root}")
    return paths


def row_to_observation(
    *,
    scenario_id: str,
    track_id_int: int,
    timestep: int,
    px: float,
    py: float,
    vx: float,
    vy: float,
    heading: float,
    object_type: str,
    width: float,
    height: float,
) -> TrackObservation:
    bbox = aabb_from_center_heading(px, py, heading, width, height)
    return TrackObservation(
        track_id=track_id_int,
        frame_index=int(timestep),
        frame_timestamp=float(timestep) * 0.1,
        center_x=float(px),
        center_y=float(py),
        velocity_x=float(vx),
        velocity_y=float(vy),
        width=float(width),
        height=float(height),
        angle=float(heading),
        confidence=1.0,
        class_id=class_id_for_type(object_type),
        class_name=str(object_type),
        bbox=bbox,
        quality={
            "confidence": 1.0,
            "rgb_brightness": 0.5,
            "thermal_contrast": 0.0,
            "occlusion_score": 0.0,
            "modality_quality": 1.0,
        },
    )


def main() -> None:
    args = parse_args()
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("This script requires pandas (and pyarrow for parquet). pip install pandas pyarrow") from exc

    root = args.av2_root.resolve()
    paths = load_parquet_paths(root)
    if args.max_files is not None:
        paths = paths[: int(args.max_files)]

    allowed_cats = {int(x.strip()) for x in args.min_categories.split(",") if x.strip()}
    history = int(args.history)
    future = int(args.future)
    window = history + future

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    static_types = {"static", "background", "construction", "unknown"}
    num_samples = 0
    num_files = 0

    with out_path.open("w", encoding="utf-8") as out_fp:
        for parquet_path in paths:
            df = pd.read_parquet(parquet_path)
            required = {
                "scenario_id",
                "track_id",
                "timestep",
                "position_x",
                "position_y",
                "heading",
                "velocity_x",
                "velocity_y",
                "object_type",
                "object_category",
                "observed",
            }
            missing = required - set(df.columns)
            if missing:
                raise ValueError(f"{parquet_path} missing columns {sorted(missing)}")

            scenario_id = str(df["scenario_id"].iloc[0])
            for track_id, tdf in df.groupby("track_id"):
                cat = int(tdf["object_category"].iloc[0])
                if cat not in allowed_cats:
                    continue
                obj_type = str(tdf["object_type"].iloc[0])
                if args.skip_static_types and obj_type.lower() in static_types:
                    continue

                # AV2：FOCAL/SCORED 轨迹在 val 上常含 observed=False 的未来段（仍带 GT 坐标），
                # 若只保留 observed=True 则无法拼出 5s+6s 等长窗口，样本数会为 0。
                tdf = tdf.sort_values("timestep")
                tdf = tdf.dropna(subset=["position_x", "position_y", "heading"])
                if len(tdf) < window:
                    continue

                w, h = object_type_to_size(obj_type)
                tid_int = stable_track_id(track_id)

                rows = list(tdf.itertuples(index=False))
                for start in range(0, len(rows) - window + 1):
                    block = rows[start : start + window]
                    timesteps = [int(r.timestep) for r in block]
                    if timesteps[-1] - timesteps[0] != window - 1:
                        continue
                    if any(timesteps[i + 1] - timesteps[i] != 1 for i in range(window - 1)):
                        continue

                    states: List[TrackObservation] = []
                    for r in block:
                        states.append(
                            row_to_observation(
                                scenario_id=scenario_id,
                                track_id_int=tid_int,
                                timestep=int(r.timestep),
                                px=float(r.position_x),
                                py=float(r.position_y),
                                vx=float(r.velocity_x),
                                vy=float(r.velocity_y),
                                heading=float(r.heading),
                                object_type=obj_type,
                                width=w,
                                height=h,
                            )
                        )

                    hist = states[:history]
                    fut = states[history:]
                    sample = MotionPredictionSample(
                        sample_id=f"{scenario_id}_tr{tid_int}_t{hist[-1].frame_index}",
                        session_id=scenario_id,
                        track_id=tid_int,
                        history=hist,
                        future=fut,
                        spatial_context={"crop_strategy": "av2_motion_forecasting", "source": "argoverse2"},
                        metadata={
                            "history_size": history,
                            "future_size": future,
                            "class_name": hist[-1].class_name,
                            "source_dataset": "argoverse2_motion_forecasting",
                            "scenario_parquet": (
                                str(parquet_path.relative_to(root))
                                if root in parquet_path.parents or parquet_path == root
                                else str(parquet_path)
                            ),
                        },
                    )
                    out_fp.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
                    num_samples += 1

            num_files += 1

    print(
        json.dumps(
            {
                "av2_root": str(root),
                "output": str(out_path),
                "parquet_files": num_files,
                "num_samples": num_samples,
                "history": history,
                "future": future,
                "min_categories": sorted(allowed_cats),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
