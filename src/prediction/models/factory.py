"""Construct motion predictor networks from training / checkpoint config."""

from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

from src.prediction.models.transformer_fusion_predictor import TransformerFusionPredictor

_DEFAULT_ARCH = "transformer_fusion"


def build_motion_predictor(model_cfg: Dict[str, Any]) -> nn.Module:
    """Return the motion predictor. Only the Transformer fusion stack is supported (v2)."""
    arch = str(model_cfg.get("architecture") or model_cfg.get("type") or _DEFAULT_ARCH).lower().replace("-", "_")

    state_dim = int(model_cfg.get("state_dim", 10))
    quality_dim = int(model_cfg.get("quality_dim", 6))
    error_dim = int(model_cfg.get("error_dim", 4))
    hidden_dim = int(model_cfg.get("hidden_dim", 64))
    future_steps = int(model_cfg.get("future_steps", 5))
    spatial_channels = int(model_cfg.get("spatial_channels", 6))

    common = dict(
        state_dim=state_dim,
        quality_dim=quality_dim,
        error_dim=error_dim,
        hidden_dim=hidden_dim,
        future_steps=future_steps,
        spatial_channels=spatial_channels,
    )

    if arch in (
        "transformer_fusion",
        "fusion_transformer",
        "trans_fusion",
        "motion_predictor",
        "motion",
        "",
    ):
        ff = int(model_cfg.get("transformer_ff_dim", 0) or 0)
        if ff <= 0:
            ff = hidden_dim * 4
        nhead = int(model_cfg.get("transformer_heads", 4))
        if hidden_dim % nhead != 0:
            raise ValueError(
                f"model.hidden_dim ({hidden_dim}) must be divisible by model.transformer_heads ({nhead})."
            )
        return TransformerFusionPredictor(
            **common,
            transformer_layers=int(model_cfg.get("transformer_layers", 2)),
            transformer_heads=nhead,
            transformer_ff_dim=ff,
            dropout=float(model_cfg.get("dropout", 0.1)),
            max_history_len=int(model_cfg.get("max_history_len", 64)),
        )

    raise ValueError(
        f"Unknown or removed model.architecture {arch!r}. "
        f"Only {_DEFAULT_ARCH!r} is supported; remove legacy keys such as spatiotemporal_fusion."
    )
