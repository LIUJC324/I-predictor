from __future__ import annotations

from typing import Dict

import torch


def displacement_errors(
    pred_points: torch.Tensor,
    target_points: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if pred_points.shape != target_points.shape:
        raise ValueError(f"Shape mismatch: pred={pred_points.shape}, target={target_points.shape}")
    distances = torch.linalg.norm(pred_points - target_points, dim=-1)
    ade = distances.mean()
    fde = distances[:, -1].mean()
    return ade, fde


def velocity_l1(
    pred_velocities: torch.Tensor,
    target_velocities: torch.Tensor,
) -> torch.Tensor:
    if pred_velocities.shape != target_velocities.shape:
        raise ValueError(f"Shape mismatch: pred={pred_velocities.shape}, target={target_velocities.shape}")
    return torch.mean(torch.abs(pred_velocities - target_velocities))


def point_rmse(
    pred_points: torch.Tensor,
    target_points: torch.Tensor,
) -> torch.Tensor:
    mse = torch.mean((pred_points - target_points) ** 2)
    return torch.sqrt(mse)


def summarize_prediction_metrics(
    pred_points: torch.Tensor,
    target_points: torch.Tensor,
    pred_velocities: torch.Tensor,
    target_velocities: torch.Tensor,
) -> Dict[str, float]:
    ade, fde = displacement_errors(pred_points=pred_points, target_points=target_points)
    vel_l1 = velocity_l1(pred_velocities=pred_velocities, target_velocities=target_velocities)
    rmse = point_rmse(pred_points=pred_points, target_points=target_points)
    return {
        "ade": float(ade.item()),
        "fde": float(fde.item()),
        "velocity_l1": float(vel_l1.item()),
        "point_rmse": float(rmse.item()),
    }
