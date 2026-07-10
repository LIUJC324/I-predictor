from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict

from src.data.structures import FrameDetections


class StreamInputError(ValueError):
    """Base error for a frame rejected before tracker mutation."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class FrameValidationError(StreamInputError):
    pass


class FrameOrderError(StreamInputError):
    pass


class SessionTransitionError(StreamInputError):
    pass


@dataclass(frozen=True, slots=True)
class StreamDecision:
    reset_tracker: bool = False
    reason: str = ""


class StreamLifecycle:
    """Validate one ordered stream and keep bounded runtime counters."""

    def __init__(
        self,
        *,
        session_transition_policy: str = "reset",
        frame_order_policy: str = "error",
    ) -> None:
        self.session_transition_policy = self._normalize_policy(
            session_transition_policy,
            name="session_transition_policy",
            allowed={"reset", "error"},
        )
        self.frame_order_policy = self._normalize_policy(
            frame_order_policy,
            name="frame_order_policy",
            allowed={"reset", "error"},
        )
        self.current_session_id: str | None = None
        self.last_frame_index: int | None = None
        self.last_frame_timestamp: float | None = None
        self.frames_received = 0
        self.frames_accepted = 0
        self.frames_processed = 0
        self.frames_rejected = 0
        self.processing_failures = 0
        self.predictions_emitted = 0
        self.session_resets = 0
        self.order_resets = 0
        self.manual_resets = 0
        self.max_active_tracks = 0
        self.last_rejection_reason = ""

    @staticmethod
    def _normalize_policy(value: str, *, name: str, allowed: set[str]) -> str:
        normalized = str(value).strip().lower()
        if normalized not in allowed:
            choices = ", ".join(sorted(allowed))
            raise ValueError(f"{name} must be one of: {choices}")
        return normalized

    def observe(self, frame: FrameDetections) -> StreamDecision:
        self.frames_received += 1
        try:
            self._validate_frame(frame)
        except StreamInputError as exc:
            self._record_rejection(exc)
            raise

        session_id = frame.session_id.strip()
        frame_index = int(frame.frame_index)
        timestamp = float(frame.frame_timestamp)
        if self.current_session_id is None:
            self._accept(session_id, frame_index, timestamp)
            return StreamDecision()

        if session_id != self.current_session_id:
            if self.session_transition_policy == "error":
                exc = SessionTransitionError(
                    f"session changed from {self.current_session_id!r} to {session_id!r}; "
                    "call reset() or use session_transition_policy='reset'",
                    code="session_transition",
                )
                self._record_rejection(exc)
                raise exc
            self.session_resets += 1
            self._accept(session_id, frame_index, timestamp)
            return StreamDecision(reset_tracker=True, reason="session_transition")

        assert self.last_frame_index is not None
        assert self.last_frame_timestamp is not None
        order_reasons = []
        if frame_index <= self.last_frame_index:
            order_reasons.append(
                f"frame_index {frame_index} <= previous {self.last_frame_index}"
            )
        if timestamp <= self.last_frame_timestamp:
            order_reasons.append(
                f"frame_timestamp {timestamp} <= previous {self.last_frame_timestamp}"
            )
        if order_reasons:
            if self.frame_order_policy == "error":
                exc = FrameOrderError(
                    "; ".join(order_reasons),
                    code="frame_order",
                )
                self._record_rejection(exc)
                raise exc
            self.order_resets += 1
            self._accept(session_id, frame_index, timestamp)
            return StreamDecision(reset_tracker=True, reason="frame_order_reset")

        self._accept(session_id, frame_index, timestamp)
        return StreamDecision()

    def reset(self, *, manual: bool = True) -> None:
        self.current_session_id = None
        self.last_frame_index = None
        self.last_frame_timestamp = None
        if manual:
            self.manual_resets += 1

    def record_processed(self, *, predictions: int, active_tracks: int) -> None:
        self.frames_processed += 1
        self.predictions_emitted += max(0, int(predictions))
        self.max_active_tracks = max(self.max_active_tracks, max(0, int(active_tracks)))

    def record_processing_failure(self) -> None:
        self.processing_failures += 1

    def snapshot(self) -> Dict[str, Any]:
        return {
            "current_session_id": self.current_session_id,
            "last_frame_index": self.last_frame_index,
            "last_frame_timestamp": self.last_frame_timestamp,
            "frames_received": self.frames_received,
            "frames_accepted": self.frames_accepted,
            "frames_processed": self.frames_processed,
            "frames_rejected": self.frames_rejected,
            "processing_failures": self.processing_failures,
            "predictions_emitted": self.predictions_emitted,
            "session_resets": self.session_resets,
            "order_resets": self.order_resets,
            "manual_resets": self.manual_resets,
            "max_active_tracks": self.max_active_tracks,
            "last_rejection_reason": self.last_rejection_reason,
        }

    def _accept(self, session_id: str, frame_index: int, timestamp: float) -> None:
        self.current_session_id = session_id
        self.last_frame_index = frame_index
        self.last_frame_timestamp = timestamp
        self.frames_accepted += 1

    def _record_rejection(self, exc: StreamInputError) -> None:
        self.frames_rejected += 1
        self.last_rejection_reason = f"{exc.code}: {exc}"

    @staticmethod
    def _validate_frame(frame: FrameDetections) -> None:
        if not isinstance(frame, FrameDetections):
            raise FrameValidationError(
                f"expected FrameDetections, got {type(frame).__name__}",
                code="frame_type",
            )
        if not frame.session_id or not frame.session_id.strip():
            raise FrameValidationError("session_id must be non-empty", code="session_id")
        if int(frame.frame_index) < 0:
            raise FrameValidationError("frame_index must be >= 0", code="frame_index")
        timestamp = float(frame.frame_timestamp)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise FrameValidationError(
                "frame_timestamp must be finite and >= 0",
                code="frame_timestamp",
            )
        if len(frame.image_size) < 2:
            raise FrameValidationError("image_size must contain width and height", code="image_size")
        width, height = float(frame.image_size[0]), float(frame.image_size[1])
        if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
            raise FrameValidationError(
                "image_size width and height must be finite and > 0",
                code="image_size",
            )
        for index, detection in enumerate(frame.detections):
            if len(detection.bbox) < 4:
                raise FrameValidationError(
                    f"detection[{index}].bbox must contain four values",
                    code="bbox",
                )
            x1, y1, x2, y2 = [float(value) for value in detection.bbox[:4]]
            if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
                raise FrameValidationError(
                    f"detection[{index}].bbox must be finite",
                    code="bbox",
                )
            if x2 <= x1 or y2 <= y1:
                raise FrameValidationError(
                    f"detection[{index}].bbox must satisfy x2>x1 and y2>y1",
                    code="bbox",
                )
            confidence = float(detection.confidence)
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise FrameValidationError(
                    f"detection[{index}].confidence must be in [0, 1]",
                    code="confidence",
                )
            if int(detection.class_id) < 0:
                raise FrameValidationError(
                    f"detection[{index}].class_id must be >= 0",
                    code="class_id",
                )
            if not detection.class_name or not detection.class_name.strip():
                raise FrameValidationError(
                    f"detection[{index}].class_name must be non-empty",
                    code="class_name",
                )
            numeric_fields = (
                detection.center_x,
                detection.center_y,
                detection.width,
                detection.height,
                detection.angle,
            )
            if any(value is None or not math.isfinite(float(value)) for value in numeric_fields):
                raise FrameValidationError(
                    f"detection[{index}] geometry must be finite",
                    code="detection_geometry",
                )
