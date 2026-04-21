"""Prediction module for i-predictor."""

from src.prediction.dataset import MotionPredictionDataset, motion_collate_fn
from src.prediction.metrics import displacement_errors, point_rmse, summarize_prediction_metrics, velocity_l1
from src.prediction.models.factory import build_motion_predictor
from src.prediction.models.fusion_components import PredictorOutput

__all__ = [
    "MotionPredictionDataset",
    "motion_collate_fn",
    "displacement_errors",
    "point_rmse",
    "summarize_prediction_metrics",
    "velocity_l1",
    "PredictorOutput",
    "build_motion_predictor",
]
