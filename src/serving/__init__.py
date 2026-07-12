"""Serving module for i-predictor."""

from src.serving.coordinates import HomographyProjector, normalize_coordinate_frame
from src.serving.model_runtime import PredictionModelRuntime
from src.serving.multistream import (
    MultiStreamPredictionService,
    MultiStreamServiceClosedError,
    MultiStreamServiceConfig,
    StreamCapacityError,
)
from src.serving.pipeline import MotionPredictionPipeline, PredictionPipelineConfig, write_predictions_jsonl
from src.serving.runtime import (
    FrameOrderError,
    FrameValidationError,
    SessionTransitionError,
    StreamDecision,
    StreamInputError,
    StreamLifecycle,
)

__all__ = [
    "HomographyProjector",
    "MotionPredictionPipeline",
    "PredictionPipelineConfig",
    "PredictionModelRuntime",
    "MultiStreamPredictionService",
    "MultiStreamServiceClosedError",
    "MultiStreamServiceConfig",
    "StreamCapacityError",
    "FrameOrderError",
    "FrameValidationError",
    "SessionTransitionError",
    "StreamDecision",
    "StreamInputError",
    "StreamLifecycle",
    "normalize_coordinate_frame",
    "write_predictions_jsonl",
]
