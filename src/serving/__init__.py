"""Serving module for i-predictor."""

from src.serving.coordinates import (
    HomographyProjector,
    build_homography_projector,
    normalize_coordinate_frame,
)
from src.serving.features import LEGACY_ZERO_CONTEXT_V1, FeatureBatch, build_feature_builder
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
    "build_homography_projector",
    "FeatureBatch",
    "LEGACY_ZERO_CONTEXT_V1",
    "build_feature_builder",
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
