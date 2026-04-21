"""Transformer-backbone motion predictor (default stack for i-predictor)."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.prediction.models.fusion_components import (
    EvolutionGate,
    ModalQualityEncoder,
    PredictorOutput,
    SpatialEncoder,
    TrajectoryHead,
)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        return x + self.pe[:, :t, :].to(dtype=x.dtype, device=x.device)


class TemporalHistoryTransformer(nn.Module):
    """Encode full history sequence with a Transformer; pool at last time step."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        nhead: int,
        ff_dim: int,
        dropout: float,
        max_history_len: int,
    ) -> None:
        super().__init__()
        if hidden_dim % nhead != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by nhead ({nhead})")
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos = SinusoidalPositionalEncoding(hidden_dim, max_len=max_history_len)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        try:
            self.encoder = nn.TransformerEncoder(layer, num_layers=int(num_layers), enable_nested_tensor=False)
        except TypeError:  # older torch
            self.encoder = nn.TransformerEncoder(layer, num_layers=int(num_layers))

    def forward(self, history_states: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(history_states)
        x = self.pos(x)
        x = self.encoder(x)
        return x[:, -1, :]


class TransformerFusionPredictor(nn.Module):
    """Multi-branch fusion predictor with Transformer temporal encoder (Pre-LN stack)."""

    def __init__(
        self,
        state_dim: int = 10,
        quality_dim: int = 6,
        error_dim: int = 4,
        hidden_dim: int = 64,
        future_steps: int = 10,
        spatial_channels: int = 6,
        *,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        transformer_ff_dim: int = 256,
        dropout: float = 0.1,
        max_history_len: int = 64,
    ) -> None:
        super().__init__()
        self.temporal_encoder = TemporalHistoryTransformer(
            input_dim=int(state_dim),
            hidden_dim=int(hidden_dim),
            num_layers=int(transformer_layers),
            nhead=int(transformer_heads),
            ff_dim=int(transformer_ff_dim),
            dropout=float(dropout),
            max_history_len=int(max_history_len),
        )
        self.spatial_encoder = SpatialEncoder(in_channels=int(spatial_channels), hidden_dim=int(hidden_dim))
        self.quality_encoder = ModalQualityEncoder(input_dim=int(quality_dim), hidden_dim=int(hidden_dim))
        self.evolution_gate = EvolutionGate(feature_dim=int(hidden_dim), error_dim=int(error_dim))
        self.short_term_proj = nn.Sequential(nn.Linear(int(hidden_dim), int(hidden_dim)), nn.SiLU(inplace=True))
        self.maneuver_proj = nn.Sequential(nn.Linear(int(hidden_dim), int(hidden_dim)), nn.SiLU(inplace=True))
        self.prediction_head = TrajectoryHead(input_dim=int(hidden_dim), future_steps=int(future_steps))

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
