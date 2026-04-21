"""Generate synthetic AV2-style parquets (>=110 steps) and convert to motion JSONL for 50/60 official window smoke tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    py = sys.executable
    train_parquet = PROJECT_ROOT / "datasets" / "raw" / "av2_official_smoke" / "train"
    val_parquet = PROJECT_ROOT / "datasets" / "raw" / "av2_official_smoke" / "val"
    train_parquet.mkdir(parents=True, exist_ok=True)
    val_parquet.mkdir(parents=True, exist_ok=True)

    synth = str(PROJECT_ROOT / "scripts" / "synth_av2_motion_smoke_parquet.py")
    run([py, synth, "--out-dir", str(train_parquet), "--num-timesteps", "120"])
    run([py, synth, "--out-dir", str(val_parquet), "--num-timesteps", "120"])

    conv = str(PROJECT_ROOT / "scripts" / "convert_av2_motion_forecasting_to_motion_jsonl.py")
    out_train = PROJECT_ROOT / "datasets" / "motion_samples" / "av2_motion_train.jsonl"
    out_val = PROJECT_ROOT / "datasets" / "motion_samples" / "av2_motion_val.jsonl"
    run(
        [
            py,
            conv,
            "--av2-root",
            str(train_parquet),
            "--output",
            str(out_train),
            "--history",
            "50",
            "--future",
            "60",
        ]
    )
    run(
        [
            py,
            conv,
            "--av2-root",
            str(val_parquet),
            "--output",
            str(out_val),
            "--history",
            "50",
            "--future",
            "60",
        ]
    )
    print(f"Wrote {out_train} and {out_val}", flush=True)


if __name__ == "__main__":
    main()
