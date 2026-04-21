"""Prediction models for i-predictor."""

from src.prediction.models.factory import build_motion_predictor
from src.prediction.models.fusion_components import PredictorOutput
from src.prediction.models.transformer_fusion_predictor import TransformerFusionPredictor

MotionPredictor = TransformerFusionPredictor

__all__ = [
    "PredictorOutput",
    "TransformerFusionPredictor",
    "MotionPredictor",
    "build_motion_predictor",
]
