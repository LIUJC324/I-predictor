from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Strip optimizer/history from a training checkpoint.")
    p.add_argument("--input", type=Path, required=True, help="Input checkpoint (best.pt/last.pt).")
    p.add_argument("--output", type=Path, required=True, help="Output checkpoint with model weights only.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import torch

    ckpt = torch.load(args.input.resolve(), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Unexpected checkpoint format: missing model_state_dict")

    model_only = {
        "model_state_dict": ckpt["model_state_dict"],
        "config": ckpt.get("config", {}),
        "epoch": 0,
        "metrics": {},
        "best_fde": float("inf"),
        "history": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model_only, args.output.resolve())
    print(
        {
            "input": str(args.input),
            "output": str(args.output),
            "keys": sorted(model_only.keys()),
        }
    )


if __name__ == "__main__":
    main()
