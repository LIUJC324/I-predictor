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


class TemporalEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 1):
        super().__init__()
        self.rnn = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)

    def forward(self, history_states: torch.Tensor) -> torch.Tensor:
        _, hidden = self.rnn(history_states)
        return hidden[-1]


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


class SpatiotemporalFusionPredictor(nn.Module):
    """First-version predictor skeleton with explicit temporal/spatial/quality evolution."""

    def __init__(
        self,
        state_dim: int = 10,
        quality_dim: int = 6,
        error_dim: int = 4,
        hidden_dim: int = 64,
        future_steps: int = 10,
        spatial_channels: int = 6,
    ) -> None:
        super().__init__()
        self.temporal_encoder = TemporalEncoder(input_dim=state_dim, hidden_dim=hidden_dim)
        self.spatial_encoder = SpatialEncoder(in_channels=spatial_channels, hidden_dim=hidden_dim)
        self.quality_encoder = ModalQualityEncoder(input_dim=quality_dim, hidden_dim=hidden_dim)
        self.evolution_gate = EvolutionGate(feature_dim=hidden_dim, error_dim=error_dim)
        self.short_term_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(inplace=True))
        self.maneuver_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(inplace=True))
        self.prediction_head = TrajectoryHead(input_dim=hidden_dim, future_steps=future_steps)

    def forward(
        self,
        history_states: torch.Tensor,
        spatial_tensor: torch.Tensor,
        quality_features: torch.Tensor,
        recent_error: torch.Tensor,
    ) -> PredictorOutput:
        temporal_feat = self.temporal_encoder(history_states)
        spatial_feat = self.spatial_encoder(spatial_tensor)
        quality_feat = self.quality_encoder(quality_features)
        fusion_weights, branch_weights = self.evolution_gate(
            temporal_feat=temporal_feat,
            spatial_feat=spatial_feat,
            quality_feat=quality_feat,
            recent_error=recent_error,
        )
        fused_feat = (
            fusion_weights[:, 0:1] * temporal_feat
            + fusion_weights[:, 1:2] * spatial_feat
            + fusion_weights[:, 2:3] * quality_feat
        )
        short_term_feat = self.short_term_proj(fused_feat)
        maneuver_feat = self.maneuver_proj(fused_feat + temporal_feat - quality_feat)
        blended_feat = branch_weights[:, 0:1] * short_term_feat + branch_weights[:, 1:2] * maneuver_feat
        points, velocities, uncertainty = self.prediction_head(blended_feat)
        return PredictorOutput(
            future_points=points,
            future_velocities=velocities,
            fusion_weights={
                "temporal": fusion_weights[:, 0],
                "spatial": fusion_weights[:, 1],
                "quality": fusion_weights[:, 2],
                "short_term_branch": branch_weights[:, 0],
                "maneuver_branch": branch_weights[:, 1],
            },
            uncertainty=uncertainty,
        )
