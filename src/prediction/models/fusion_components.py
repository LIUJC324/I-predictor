"""Shared building blocks for the motion predictor (spatial / quality / gating / heads)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import nn


@dataclass(slots=True)
class PredictorOutput:
    future_points: torch.Tensor
    future_velocities: torch.Tensor
    fusion_weights: Dict[str, torch.Tensor]
    uncertainty: torch.Tensor


class SpatialEncoder(nn.Module):
    def __init__(self, in_channels: int = 6, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, spatial_tensor: torch.Tensor) -> torch.Tensor:
        return self.encoder(spatial_tensor).flatten(1)


class ModalQualityEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, quality_features: torch.Tensor) -> torch.Tensor:
        return self.encoder(quality_features)


class EvolutionGate(nn.Module):
    def __init__(self, feature_dim: int, error_dim: int):
        super().__init__()
        gate_dim = feature_dim * 3 + error_dim
        self.fusion_gate = nn.Sequential(
            nn.Linear(gate_dim, feature_dim),
            nn.SiLU(inplace=True),
            nn.Linear(feature_dim, 3),
        )
        self.branch_gate = nn.Sequential(
            nn.Linear(gate_dim, feature_dim),
            nn.SiLU(inplace=True),
            nn.Linear(feature_dim, 2),
        )

    def forward(
        self,
        temporal_feat: torch.Tensor,
        spatial_feat: torch.Tensor,
        quality_feat: torch.Tensor,
        recent_error: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gate_input = torch.cat([temporal_feat, spatial_feat, quality_feat, recent_error], dim=-1)
        fusion_weights = torch.softmax(self.fusion_gate(gate_input), dim=-1)
        branch_weights = torch.softmax(self.branch_gate(gate_input), dim=-1)
        return fusion_weights, branch_weights


class TrajectoryHead(nn.Module):
    def __init__(self, input_dim: int, future_steps: int):
        super().__init__()
        self.future_steps = int(future_steps)
        self.point_head = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.SiLU(inplace=True),
            nn.Linear(input_dim, future_steps * 2),
        )
        self.velocity_head = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.SiLU(inplace=True),
            nn.Linear(input_dim, future_steps * 2),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(input_dim, max(input_dim // 2, 8)),
            nn.SiLU(inplace=True),
            nn.Linear(max(input_dim // 2, 8), future_steps),
            nn.Softplus(),
        )

    def forward(self, fused_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        points = self.point_head(fused_feat).view(fused_feat.shape[0], self.future_steps, 2)
        velocities = self.velocity_head(fused_feat).view(fused_feat.shape[0], self.future_steps, 2)
        uncertainty = self.uncertainty_head(fused_feat)
        return points, velocities, uncertainty
