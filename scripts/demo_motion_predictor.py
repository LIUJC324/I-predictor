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
    parser.add_argument(
        "--quality-feature-schema",
        type=str,
        default="legacy_v1",
        help="Quality feature schema used to encode samples (legacy_v1 or diagnostic_v2).",
    )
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
    from src.prediction.models import build_motion_predictor

    dataset = MotionPredictionDataset(
        sample_path=args.samples,
        quality_feature_schema=args.quality_feature_schema,
    )
    item = dataset[min(max(args.index, 0), len(dataset) - 1)]

    model_cfg: dict
    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model_cfg = dict((checkpoint.get("config") or {}).get("model") or {})
    else:
        model_cfg = {
            "architecture": "transformer_fusion",
            "state_dim": int(item["history_states"].shape[-1]),
            "quality_dim": int(item["quality_features"].shape[-1]),
            "error_dim": int(item["recent_error"].shape[-1]),
            "hidden_dim": 128,
            "future_steps": int(item["target_points"].shape[0]),
            "spatial_channels": int(item["spatial_tensor"].shape[0]),
            "transformer_layers": 3,
            "transformer_heads": 8,
            "transformer_ff_dim": 512,
            "dropout": 0.1,
            "max_history_len": 32,
        }
    model = build_motion_predictor(model_cfg)
    if args.checkpoint is not None:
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
