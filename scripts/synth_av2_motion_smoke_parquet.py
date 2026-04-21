from __future__ import annotations

"""
Write one minimal AV2-style motion forecasting parquet (tabular schema) under --out-dir
for pipeline smoke tests. Not real driving data.

Schema matches av2-api scenario_serialization wide format.
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--num-timesteps",
        type=int,
        default=20,
        help="Timesteps per scenario (10 Hz). Use >= 110 for --history 50 --future 60 convert (e.g. 120).",
    )
    return p.parse_args()


def build_scenario_rows(
    *,
    scenario_id: str,
    start_ts: int,
    end_ts: int,
    num_ts: int,
    focal: str,
    city: str,
) -> list:
    rows: list = []

    def add_track(track_id: str, cat: int, vx: float, vy: float, x0: float, y0: float) -> None:
        for t in range(num_ts):
            x = x0 + vx * t * 0.1
            y = y0 + vy * t * 0.1
            rows.append(
                {
                    "observed": True,
                    "track_id": track_id,
                    "object_type": "vehicle",
                    "object_category": cat,
                    "timestep": t,
                    "position_x": x,
                    "position_y": y,
                    "heading": 0.0,
                    "velocity_x": vx,
                    "velocity_y": vy,
                    "scenario_id": scenario_id,
                    "start_timestamp": start_ts,
                    "end_timestamp": end_ts,
                    "num_timestamps": num_ts,
                    "focal_track_id": focal,
                    "city": city,
                }
            )

    add_track("t1", 3, 10.0, 0.1, 0.0, 0.0)
    add_track("t2", 2, -2.0, 0.5, 50.0, 10.0)
    return rows


def main() -> None:
    args = parse_args()
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pip install pandas pyarrow") from exc

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    nts = max(2, int(args.num_timesteps))

    scenarios = [
        ("scenario_synth_smoke.parquet", "synth_smoke", 0, 10_000_000_000, "t1"),
        ("scenario_synth_smoke_b.parquet", "synth_smoke_b", 1, 11_000_000_000, "t1"),
    ]
    for fname, sid, st, en, focal in scenarios:
        rows = build_scenario_rows(
            scenario_id=sid,
            start_ts=st,
            end_ts=en,
            num_ts=nts,
            focal=focal,
            city="synth",
        )
        path = out_dir / fname
        pd.DataFrame(rows).to_parquet(path, index=False)
        print(f"wrote {path} rows={len(rows)}")


if __name__ == "__main__":
    main()
