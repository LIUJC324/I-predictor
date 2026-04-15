from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a minimal motion predictor demo on one sample.")
    parser.add_argument("--samples", type=Path, required=True, help="JSONL motion sample file.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional trained checkpoint.")
    parser.add_argument("--index", type=int, default=0, help="Sample index to inspect.")
    return parser.parse_args()


def ensure_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("demo_motion_predictor.py requires PyTorch.") from exc
    return torch


def main() -> None:
    args = parse_args()
    torch = ensure_torch()

    from src.prediction.dataset import MotionPredictionDataset
    from src.prediction.models import SpatiotemporalFusionPredictor

    dataset = MotionPredictionDataset(sample_path=args.samples)
    item = dataset[min(max(args.index, 0), len(dataset) - 1)]

    model = SpatiotemporalFusionPredictor(future_steps=item["target_points"].shape[0])
    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()

    with torch.no_grad():
        output = model(
            history_states=item["history_states"].unsqueeze(0),
            spatial_tensor=item["spatial_tensor"].unsqueeze(0),
            quality_features=item["quality_features"].unsqueeze(0),
            recent_error=item["recent_error"].unsqueeze(0),
        )

    result = {
        "sample_index": int(args.index),
        "history_shape": list(item["history_states"].shape),
        "future_steps": int(item["target_points"].shape[0]),
        "pred_future_points": output.future_points.squeeze(0).tolist(),
        "pred_future_velocities": output.future_velocities.squeeze(0).tolist(),
        "fusion_weights": {key: value.squeeze(0).tolist() if value.ndim > 0 else float(value.item()) for key, value in output.fusion_weights.items()},
        "uncertainty": output.uncertainty.squeeze(0).tolist(),
        "target_future_points": item["target_points"].tolist(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
