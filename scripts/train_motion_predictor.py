from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the i-predictor motion predictor.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default_motion_predictor.yaml")
    return parser.parse_args()


def load_config(path: Path) -> Dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("train_motion_predictor.py requires PyYAML to read YAML configs.") from exc
    with path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "train_motion_predictor.py requires PyTorch. Install torch in this environment first."
        ) from exc
    return torch


def ensure_run_dir(base_dir: Path) -> Path:
    run_dir = base_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config.resolve())
    torch = ensure_torch()

    from torch.utils.data import DataLoader, random_split

    from src.prediction.dataset import MotionPredictionDataset, motion_collate_fn
    from src.prediction.metrics import summarize_prediction_metrics
    from src.prediction.models import SpatiotemporalFusionPredictor

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]

    dataset = MotionPredictionDataset(
        sample_path=data_cfg["samples_path"],
        spatial_size=int(data_cfg.get("spatial_size", 32)),
        default_spatial_channels=int(data_cfg.get("spatial_channels", 6)),
    )
    val_ratio = float(data_cfg.get("val_ratio", 0.2))
    val_size = max(1, int(len(dataset) * val_ratio))
    train_size = max(1, len(dataset) - val_size)
    if train_size + val_size > len(dataset):
        val_size = len(dataset) - train_size
    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(
        train_set,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=motion_collate_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=motion_collate_fn,
    )

    device_name = str(train_cfg.get("device", "cpu"))
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")

    model = SpatiotemporalFusionPredictor(
        state_dim=int(model_cfg.get("state_dim", 10)),
        quality_dim=int(model_cfg.get("quality_dim", 6)),
        error_dim=int(model_cfg.get("error_dim", 4)),
        hidden_dim=int(model_cfg.get("hidden_dim", 64)),
        future_steps=int(model_cfg.get("future_steps", 5)),
        spatial_channels=int(model_cfg.get("spatial_channels", 6)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    point_loss_weight = float(train_cfg.get("point_loss_weight", 1.0))
    velocity_loss_weight = float(train_cfg.get("velocity_loss_weight", 0.2))
    uncertainty_loss_weight = float(train_cfg.get("uncertainty_loss_weight", 0.0))
    epochs = int(train_cfg.get("epochs", 20))

    run_dir = ensure_run_dir(Path(train_cfg.get("output_dir", PROJECT_ROOT / "outputs" / "train_runs")))
    write_json(run_dir / "resolved_config.json", cfg)

    best_fde = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        for batch in train_loader:
            history_states = batch["history_states"].to(device)
            spatial_tensor = batch["spatial_tensor"].to(device)
            quality_features = batch["quality_features"].to(device)
            recent_error = batch["recent_error"].to(device)
            target_points = batch["target_points"].to(device)
            target_velocities = batch["target_velocities"].to(device)

            output = model(
                history_states=history_states,
                spatial_tensor=spatial_tensor,
                quality_features=quality_features,
                recent_error=recent_error,
            )
            point_loss = torch.nn.functional.smooth_l1_loss(output.future_points, target_points)
            velocity_loss = torch.nn.functional.smooth_l1_loss(output.future_velocities, target_velocities)
            uncertainty_reg = output.uncertainty.mean()
            loss = (
                point_loss_weight * point_loss
                + velocity_loss_weight * velocity_loss
                + uncertainty_loss_weight * uncertainty_reg
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item())
            train_batches += 1

        model.eval()
        eval_metrics = {"ade": 0.0, "fde": 0.0, "velocity_l1": 0.0, "point_rmse": 0.0}
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                history_states = batch["history_states"].to(device)
                spatial_tensor = batch["spatial_tensor"].to(device)
                quality_features = batch["quality_features"].to(device)
                recent_error = batch["recent_error"].to(device)
                target_points = batch["target_points"].to(device)
                target_velocities = batch["target_velocities"].to(device)

                output = model(
                    history_states=history_states,
                    spatial_tensor=spatial_tensor,
                    quality_features=quality_features,
                    recent_error=recent_error,
                )
                metrics = summarize_prediction_metrics(
                    pred_points=output.future_points,
                    target_points=target_points,
                    pred_velocities=output.future_velocities,
                    target_velocities=target_velocities,
                )
                for key, value in metrics.items():
                    eval_metrics[key] += float(value)
                val_batches += 1

        if val_batches > 0:
            eval_metrics = {key: value / val_batches for key, value in eval_metrics.items()}
        epoch_row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(train_batches, 1),
            **eval_metrics,
        }
        history.append(epoch_row)
        print(json.dumps(epoch_row, ensure_ascii=False))

        if eval_metrics["fde"] < best_fde:
            best_fde = eval_metrics["fde"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "metrics": eval_metrics,
                },
                run_dir / "best.pt",
            )

    write_json(
        run_dir / "training_summary.json",
        {
            "run_dir": str(run_dir),
            "best_fde": best_fde,
            "history": history,
            "num_train": train_size,
            "num_val": val_size,
        },
    )


if __name__ == "__main__":
    main()
