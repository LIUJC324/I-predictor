from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def bbox_center(bbox: List[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


@dataclass(slots=True)
class DetectionObservation:
    bbox: List[float]
    confidence: float
    class_id: int
    class_name: str
    detection_id: Optional[str] = None
    center_x: Optional[float] = None
    center_y: Optional[float] = None
    width: Optional[float] = None
    height: Optional[float] = None
    angle: float = 0.0
    rgb_brightness: Optional[float] = None
    thermal_contrast: Optional[float] = None
    occlusion_score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.center_x is None or self.center_y is None:
            self.center_x, self.center_y = bbox_center(self.bbox)
        if self.width is None or self.height is None:
            x1, y1, x2, y2 = [float(v) for v in self.bbox[:4]]
            self.width = max(0.0, x2 - x1)
            self.height = max(0.0, y2 - y1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detection_id": self.detection_id,
            "bbox": [round(float(v), 4) for v in self.bbox],
            "confidence": round(float(self.confidence), 6),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "center_x": round(float(self.center_x or 0.0), 4),
            "center_y": round(float(self.center_y or 0.0), 4),
            "width": round(float(self.width or 0.0), 4),
            "height": round(float(self.height or 0.0), 4),
            "angle": round(float(self.angle), 6),
            "rgb_brightness": None if self.rgb_brightness is None else round(float(self.rgb_brightness), 6),
            "thermal_contrast": None if self.thermal_contrast is None else round(float(self.thermal_contrast), 6),
            "occlusion_score": None if self.occlusion_score is None else round(float(self.occlusion_score), 6),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "DetectionObservation":
        return cls(
            detection_id=payload.get("detection_id"),
            bbox=list(payload.get("bbox", [0.0, 0.0, 0.0, 0.0])),
            confidence=float(payload.get("confidence", 0.0)),
            class_id=int(payload.get("class_id", -1)),
            class_name=str(payload.get("class_name", "")),
            center_x=payload.get("center_x"),
            center_y=payload.get("center_y"),
            width=payload.get("width"),
            height=payload.get("height"),
            angle=float(payload.get("angle", 0.0)),
            rgb_brightness=payload.get("rgb_brightness"),
            thermal_contrast=payload.get("thermal_contrast"),
            occlusion_score=payload.get("occlusion_score"),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(slots=True)
class FrameDetections:
    session_id: str
    frame_index: int
    frame_timestamp: float
    image_size: List[int]
    model_version: str
    detections: List[DetectionObservation] = field(default_factory=list)
    source_type: str = "stream"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "frame_index": int(self.frame_index),
            "frame_timestamp": float(self.frame_timestamp),
            "image_size": [int(v) for v in self.image_size[:2]],
            "model_version": self.model_version,
            "source_type": self.source_type,
            "detections": [item.to_dict() for item in self.detections],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "FrameDetections":
        detections = [DetectionObservation.from_dict(item) for item in payload.get("detections", [])]
        return cls(
            session_id=str(payload.get("session_id", payload.get("sessionId", ""))),
            frame_index=int(payload.get("frame_index", payload.get("frameIndex", 0))),
            frame_timestamp=float(payload.get("frame_timestamp", payload.get("frameTimestamp", 0.0))),
            image_size=list(payload.get("image_size", payload.get("imageSize", [0, 0]))),
            model_version=str(payload.get("model_version", payload.get("modelVersion", ""))),
            source_type=str(payload.get("source_type", payload.get("sourceType", "stream"))),
            detections=detections,
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(slots=True)
class TrackObservation:
    track_id: int
    frame_index: int
    frame_timestamp: float
    center_x: float
    center_y: float
    velocity_x: float
    velocity_y: float
    width: float
    height: float
    angle: float
    confidence: float
    class_id: int
    class_name: str
    bbox: List[float]
    quality: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "frame_index": int(self.frame_index),
            "frame_timestamp": float(self.frame_timestamp),
            "center_x": round(float(self.center_x), 4),
            "center_y": round(float(self.center_y), 4),
            "velocity_x": round(float(self.velocity_x), 6),
            "velocity_y": round(float(self.velocity_y), 6),
            "width": round(float(self.width), 4),
            "height": round(float(self.height), 4),
            "angle": round(float(self.angle), 6),
            "confidence": round(float(self.confidence), 6),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "bbox": [round(float(v), 4) for v in self.bbox],
            "quality": {key: round(float(value), 6) for key, value in self.quality.items()},
        }


@dataclass(slots=True)
class MotionPredictionSample:
    sample_id: str
    session_id: str
    track_id: int
    history: List[TrackObservation]
    future: List[TrackObservation]
    spatial_context: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "session_id": self.session_id,
            "track_id": int(self.track_id),
            "history": [item.to_dict() for item in self.history],
            "future": [item.to_dict() for item in self.future],
            "spatial_context": dict(self.spatial_context),
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class TrajectoryPrediction:
    track_id: int
    future_points: List[List[float]]
    future_velocities: List[List[float]] = field(default_factory=list)
    fusion_weights: Dict[str, float] = field(default_factory=dict)
    uncertainty: List[float] = field(default_factory=list)
    coordinate_frame: str = "pixel"
    prediction_status: str = "ok"
    history_points: List[List[float]] = field(default_factory=list)
    quality_diagnostics: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "coordinate_frame": self.coordinate_frame,
            "prediction_status": self.prediction_status,
            "history_points": [[round(float(v), 4) for v in pair[:2]] for pair in self.history_points],
            "future_points": [[round(float(v), 4) for v in pair[:2]] for pair in self.future_points],
            "future_velocities": [[round(float(v), 6) for v in pair[:2]] for pair in self.future_velocities],
            "fusion_weights": {key: round(float(value), 6) for key, value in self.fusion_weights.items()},
            "uncertainty": [round(float(v), 6) for v in self.uncertainty],
            "quality_diagnostics": {key: round(float(value), 6) for key, value in self.quality_diagnostics.items()},
            "metadata": dict(self.metadata),
        }
