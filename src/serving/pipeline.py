from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, List, Optional

import numpy as np

from src.data.structures import FrameDetections, TrackObservation, TrajectoryPrediction
from src.serving.coordinates import build_homography_projector, normalize_coordinate_frame
from src.serving.features import LEGACY_ZERO_CONTEXT_V1, build_feature_builder
from src.serving.model_runtime import PredictionModelRuntime
from src.serving.runtime import StreamLifecycle
from src.tracking import build_track_manager


@dataclass(slots=True)
class PredictionPipelineConfig:
    checkpoint_path: Path
    device: str = "auto"
    tracker_type: str = "simple_iou"
    tracker_iou_threshold: float = 0.3
    max_missed_frames: int = 6
    max_history: int = 32
    history_size: int = 8
    min_track_age: int = 1
    max_bbox_area_ratio: float = 1.0
    max_velocity_delta_norm: float = 0.0
    coordinate_frame: str = "pixel"
    homography_pixel_to_ground: Optional[List[float]] = None
    homography_config_path: Optional[Path] = None
    max_mean_uncertainty: float = 0.0
    feature_contract: str = LEGACY_ZERO_CONTEXT_V1
    sort_second_stage_iou: float = 0.15
    sort_high_confidence: float = 0.5
    sort_max_center_distance: float = 180.0
    center_fallback_distance: float = 0.0
    center_fallback_min_iou: float = 0.0
    center_fallback_max_speed: float = 0.0
    center_fallback_max_scale_ratio: float = 0.0
    center_fallback_min_velocity_cosine: float = -1.0
    byte_track_frame_rate: int = 30
    byte_track_high_threshold: float = 0.25
    byte_track_low_threshold: float = 0.10
    byte_track_new_track_threshold: float = 0.25
    byte_track_buffer: int = 30
    byte_track_match_threshold: float = 0.80
    byte_track_fuse_score: bool = True
    session_transition_policy: str = "reset"
    frame_order_policy: str = "error"
    metadata: dict[str, Any] = field(default_factory=dict)


class MotionPredictionPipeline:
    """Stateful online inference pipeline for detection frames.

    The pipeline owns the tracker and model. Each call to `update` ingests one
    standardized FrameDetections object and returns one TrajectoryPrediction per
    active track. Tracks that are too young or low quality are returned with a
    non-`ok` prediction_status and empty future points.
    """

    def __init__(
        self,
        config: PredictionPipelineConfig,
        *,
        model_runtime: PredictionModelRuntime | None = None,
    ) -> None:
        self.config = config
        self.coordinate_frame = normalize_coordinate_frame(config.coordinate_frame)
        runtime = model_runtime or PredictionModelRuntime(
            checkpoint_path=config.checkpoint_path,
            device=config.device,
        )
        configured_checkpoint = Path(config.checkpoint_path).resolve()
        if runtime.checkpoint_path != configured_checkpoint:
            raise ValueError(
                f"model runtime checkpoint {runtime.checkpoint_path} does not match "
                f"pipeline checkpoint {configured_checkpoint}"
            )
        self.model_runtime = runtime
        self.torch = runtime.torch
        self.device = runtime.device
        self.device_note = runtime.device_note
        self.checkpoint_config = runtime.checkpoint_config
        self.model_cfg = runtime.model_cfg
        self.data_cfg = runtime.data_cfg
        self.agent_centric = bool(self.data_cfg.get("agent_centric", False))
        self.quality_feature_schema = str(self.data_cfg.get("quality_feature_schema", "legacy_v1"))
        self.future_steps = int(self.model_cfg.get("future_steps", 5))
        self.spatial_size = int(self.data_cfg.get("spatial_size", 32))
        self.spatial_channels = int(self.model_cfg.get("spatial_channels", self.data_cfg.get("spatial_channels", 6)))
        self.model = runtime.model
        self.feature_builder = build_feature_builder(config.feature_contract)
        self.feature_disclosure = self.feature_builder.disclosure
        self.tracker = build_track_manager(
            tracker_type=config.tracker_type,
            iou_threshold=config.tracker_iou_threshold,
            max_missed_frames=config.max_missed_frames,
            max_history=max(config.max_history, config.history_size + self.future_steps),
            second_stage_iou_threshold=config.sort_second_stage_iou,
            high_confidence_threshold=config.sort_high_confidence,
            max_center_distance=config.sort_max_center_distance,
            center_fallback_distance=config.center_fallback_distance,
            center_fallback_min_iou=config.center_fallback_min_iou,
            center_fallback_max_speed=config.center_fallback_max_speed,
            center_fallback_max_scale_ratio=config.center_fallback_max_scale_ratio,
            center_fallback_min_velocity_cosine=config.center_fallback_min_velocity_cosine,
            byte_track_frame_rate=config.byte_track_frame_rate,
            byte_track_high_threshold=config.byte_track_high_threshold,
            byte_track_low_threshold=config.byte_track_low_threshold,
            byte_track_new_track_threshold=config.byte_track_new_track_threshold,
            byte_track_buffer=config.byte_track_buffer,
            byte_track_match_threshold=config.byte_track_match_threshold,
            byte_track_fuse_score=config.byte_track_fuse_score,
        )
        self.lifecycle = StreamLifecycle(
            session_transition_policy=config.session_transition_policy,
            frame_order_policy=config.frame_order_policy,
        )
        self.projector = build_homography_projector(
            flat_values=config.homography_pixel_to_ground,
            config_path=config.homography_config_path,
        )
        if self.coordinate_frame == "ground_plane" and self.projector is None:
            raise ValueError("coordinate_frame=ground_plane requires homography_pixel_to_ground")

    def reset(self) -> None:
        self.tracker.reset()
        self.lifecycle.reset(manual=True)

    def runtime_stats(self) -> dict[str, Any]:
        feature_disclosure = self._feature_metadata()
        return {
            **self.lifecycle.snapshot(),
            "tracker_type": self.config.tracker_type,
            "session_transition_policy": self.config.session_transition_policy,
            "frame_order_policy": self.config.frame_order_policy,
            "runtime_instance_id": self.model_runtime.runtime_instance_id,
            **feature_disclosure,
        }

    def update(self, frame: FrameDetections) -> List[TrajectoryPrediction]:
        decision = self.lifecycle.observe(frame)
        if decision.reset_tracker:
            self.tracker.reset()
        try:
            self.tracker.update(frame)
            active_tracks = self.tracker.active_tracks()
            histories: List[List[TrackObservation]] = []
            with self.torch.no_grad():
                for track in active_tracks.values():
                    history = track.recent_observations()
                    if not history:
                        continue
                    histories.append(history)
                predictions = self._predict_tracks(histories)
        except Exception:
            self.lifecycle.record_processing_failure()
            self.tracker.reset()
            self.lifecycle.reset(manual=False)
            raise
        self.lifecycle.record_processed(
            predictions=len(predictions),
            active_tracks=len(active_tracks),
        )
        return predictions

    def _predict_track(self, history: List[TrackObservation]) -> TrajectoryPrediction:
        return self._predict_tracks([history])[0]

    def _predict_tracks(
        self,
        histories: List[List[TrackObservation]],
    ) -> List[TrajectoryPrediction]:
        predictions: List[TrajectoryPrediction | None] = [None] * len(histories)
        prepared: List[
            tuple[
                int,
                TrackObservation,
                List[List[float]],
                dict[str, float],
                Any,
                Optional[tuple[float, float, float]],
                Any,
            ]
        ] = []

        for index, history in enumerate(histories):
            last = history[-1]
            status = self._prediction_status(history)
            history_points = [
                [float(item.center_x), float(item.center_y)]
                for item in history[-self.config.history_size:]
            ]
            quality = self._quality_diagnostics(last)
            if status != "ok":
                predictions[index] = TrajectoryPrediction(
                    track_id=last.track_id,
                    future_points=[],
                    coordinate_frame=self.coordinate_frame,
                    prediction_status=status,
                    history_points=self._history_points_for_output(history_points, last),
                    quality_diagnostics=quality,
                    metadata=self._metadata(last),
                )
                continue

            input_history = history[-self.config.history_size:]
            history_states, ego_ref = self._encode_history_states(input_history)
            quality_features = self._encode_quality_features(input_history[-1])
            prepared.append(
                (
                    index,
                    last,
                    history_points,
                    quality,
                    history_states,
                    ego_ref,
                    quality_features,
                )
            )

        if not prepared:
            return [prediction for prediction in predictions if prediction is not None]

        history_states = self.torch.cat([item[4] for item in prepared], dim=0)
        quality_features = self.torch.cat([item[6] for item in prepared], dim=0)
        batch_size = len(prepared)
        feature_batch = self.feature_builder.build(
            batch_size=batch_size,
            spatial_channels=self.spatial_channels,
            spatial_size=self.spatial_size,
            torch_module=self.torch,
            device=self.device,
        )
        output = self.model_runtime.forward(
            history_states=history_states.to(self.device),
            spatial_tensor=feature_batch.spatial_tensor,
            quality_features=quality_features.to(self.device),
            recent_error=feature_batch.recent_error,
        )
        points_batch = output.future_points.detach().float().cpu().numpy()
        velocities_batch = output.future_velocities.detach().float().cpu().numpy()
        uncertainty_batch = output.uncertainty.detach().float().cpu().numpy()
        fusion_weights_batch = {
            key: value.detach().float().cpu().numpy()
            for key, value in output.fusion_weights.items()
        }

        for batch_index, prepared_item in enumerate(prepared):
            index, last, history_points, quality, _, ego_ref, _ = prepared_item
            points = np.nan_to_num(
                points_batch[batch_index],
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            velocities = velocities_batch[batch_index]
            uncertainty = uncertainty_batch[batch_index]
            if (
                self.agent_centric
                and self.coordinate_frame in {"pixel", "ground_plane"}
                and ego_ref is not None
            ):
                points = self._local_to_pixel(points, *ego_ref)
            point_rows = [[float(x), float(y)] for x, y in points[:, :2]]
            if self.coordinate_frame == "ground_plane":
                point_rows = self._project_if_needed(point_rows)
                history_points = self._project_if_needed(history_points)
            elif self.coordinate_frame == "agent_centric":
                if not self.agent_centric:
                    point_rows = self._pixel_to_last_agent(point_rows, last)
                history_points = self._pixel_to_last_agent(history_points, last)
            else:
                history_points = self._project_if_needed(history_points)
            mean_uncertainty = float(np.mean(uncertainty)) if uncertainty.size else 0.0
            prediction_status = (
                "high_uncertainty"
                if (
                    self.config.max_mean_uncertainty > 0
                    and mean_uncertainty > self.config.max_mean_uncertainty
                )
                else "ok"
            )
            predictions[index] = TrajectoryPrediction(
                track_id=last.track_id,
                future_points=point_rows if prediction_status == "ok" else [],
                future_velocities=[
                    [float(x), float(y)]
                    for x, y in velocities[:, :2]
                ],
                fusion_weights={
                    key: float(values[batch_index])
                    for key, values in fusion_weights_batch.items()
                },
                uncertainty=[float(v) for v in uncertainty.tolist()],
                coordinate_frame=self.coordinate_frame,
                prediction_status=prediction_status,
                history_points=history_points,
                quality_diagnostics={**quality, "mean_uncertainty": mean_uncertainty},
                metadata=self._metadata(last),
            )

        if any(prediction is None for prediction in predictions):
            raise RuntimeError("batch prediction left an unfilled result slot")
        return [prediction for prediction in predictions if prediction is not None]

    def _prediction_status(self, history: List[TrackObservation]) -> str:
        if len(history) < int(self.config.history_size):
            return "history_too_short"
        quality = history[-1].quality or {}
        if float(quality.get("track_age", 0.0)) < float(self.config.min_track_age):
            return "track_too_young"
        if float(quality.get("bbox_area_ratio", 0.0)) > float(self.config.max_bbox_area_ratio):
            return "large_bbox"
        if self.config.max_velocity_delta_norm > 0 and float(quality.get("velocity_delta_norm", 0.0)) > float(self.config.max_velocity_delta_norm):
            return "velocity_jump"
        return "ok"

    def _metadata(self, last: TrackObservation) -> dict[str, Any]:
        metadata = {
            "class_id": int(last.class_id),
            "class_name": last.class_name,
            "frame_index": int(last.frame_index),
            "frame_timestamp": float(last.frame_timestamp),
            "device_note": self.device_note,
            "tracker_type": self.config.tracker_type,
            "session_id": self.lifecycle.current_session_id,
            **self._feature_metadata(),
        }
        projector = getattr(self, "projector", None)
        if projector is not None:
            metadata.update(
                {
                    "calibration_id": projector.calibration_id,
                    "coordinate_units": projector.units,
                    "calibration_source": projector.source,
                }
            )
        return metadata

    def _feature_metadata(self) -> dict[str, str]:
        disclosure = getattr(self, "feature_disclosure", None)
        if isinstance(disclosure, dict):
            return dict(disclosure)
        contract = str(
            getattr(getattr(self, "config", None), "feature_contract", LEGACY_ZERO_CONTEXT_V1)
        )
        return {
            "feature_contract": contract,
            "spatial_context_status": "legacy_zero_unavailable",
            "recent_error_status": "legacy_zero_unavailable",
        }

    @staticmethod
    def _quality_diagnostics(last: TrackObservation) -> dict[str, float]:
        quality = last.quality or {}
        return {
            "confidence": float(last.confidence),
            "track_age": float(quality.get("track_age", 0.0)),
            "miss_streak": float(quality.get("track_miss_streak", 0.0)),
            "bbox_area_ratio": float(quality.get("bbox_area_ratio", 0.0)),
            "velocity_jump": float(quality.get("velocity_delta_norm", 0.0)),
            "crowding_overlap": float(quality.get("crowding_overlap", 0.0)),
            "association_score": float(quality.get("association_score", 0.0)),
            "association_center_fallback": float(quality.get("association_center_fallback", 0.0)),
            "association_center_speed": float(quality.get("association_center_speed", 0.0)),
            "association_scale_ratio": float(quality.get("association_scale_ratio", 1.0)),
            "association_velocity_cosine": float(quality.get("association_velocity_cosine", 1.0)),
            "tracker_is_sort_like": float(quality.get("tracker_is_sort_like", 0.0)),
            "tracker_is_byte_track": float(quality.get("tracker_is_byte_track", 0.0)),
            "byte_track_instance_scoped_ids": float(
                quality.get("byte_track_instance_scoped_ids", 0.0)
            ),
        }

    def _encode_history_states(self, history: List[TrackObservation]) -> tuple[Any, Optional[tuple[float, float, float]]]:
        if not self.agent_centric:
            rows = [self._history_row(item) for item in history]
            return self.torch.tensor(rows, dtype=self.torch.float32).unsqueeze(0), None
        from src.prediction.dataset import _agent_centric_history_future

        last = history[-1]
        ref = (float(last.center_x), float(last.center_y), float(last.angle))
        transformed, _ = _agent_centric_history_future([self._obs_to_dict(item) for item in history], [])
        rows = [self._history_row_from_dict(item) for item in transformed]
        return self.torch.tensor(rows, dtype=self.torch.float32).unsqueeze(0), ref

    def _encode_quality_features(self, last: TrackObservation) -> Any:
        quality = last.quality or {}
        vx, vy = float(last.velocity_x), float(last.velocity_y)
        speed_norm = math.hypot(vx, vy)
        if self.quality_feature_schema == "diagnostic_v2":
            rows = [
                float(quality.get("confidence", last.confidence)),
                float(quality.get("occlusion_score", 0.0)),
                float(quality.get("track_age_norm", 0.0)),
                float(quality.get("track_miss_streak_ratio", 0.0)),
                float(quality.get("crowding_overlap", 0.0)),
                float(quality.get("velocity_smoothness", 1.0 / (1.0 + speed_norm))),
            ]
        else:
            rows = [
                float(quality.get("confidence", last.confidence)),
                float(quality.get("rgb_brightness", 0.0)),
                float(quality.get("thermal_contrast", 0.0)),
                float(quality.get("occlusion_score", 0.0)),
                float(quality.get("modality_quality", 0.0)),
                speed_norm,
            ]
        return self.torch.tensor(rows, dtype=self.torch.float32).unsqueeze(0)

    @staticmethod
    def _obs_to_dict(item: TrackObservation) -> dict[str, Any]:
        return {
            "center_x": float(item.center_x),
            "center_y": float(item.center_y),
            "velocity_x": float(item.velocity_x),
            "velocity_y": float(item.velocity_y),
            "width": float(item.width),
            "height": float(item.height),
            "angle": float(item.angle),
            "confidence": float(item.confidence),
            "quality": dict(item.quality or {}),
        }

    @staticmethod
    def _history_row(item: TrackObservation) -> list[float]:
        quality = item.quality or {}
        return [
            float(item.center_x),
            float(item.center_y),
            float(item.velocity_x),
            float(item.velocity_y),
            float(item.width),
            float(item.height),
            float(item.angle),
            float(item.confidence),
            float(quality.get("modality_quality", 0.0)),
            float(quality.get("occlusion_score", 0.0)),
        ]

    @staticmethod
    def _history_row_from_dict(item: dict[str, Any]) -> list[float]:
        quality = item.get("quality") or {}
        return [
            float(item.get("center_x", 0.0)),
            float(item.get("center_y", 0.0)),
            float(item.get("velocity_x", 0.0)),
            float(item.get("velocity_y", 0.0)),
            float(item.get("width", 0.0)),
            float(item.get("height", 0.0)),
            float(item.get("angle", 0.0)),
            float(item.get("confidence", 0.0)),
            float(quality.get("modality_quality", 0.0)),
            float(quality.get("occlusion_score", 0.0)),
        ]

    @staticmethod
    def _local_to_pixel(points: np.ndarray, ref_cx: float, ref_cy: float, ref_h: float) -> np.ndarray:
        c, s = math.cos(ref_h), math.sin(ref_h)
        out = np.empty_like(points, dtype=np.float64)
        for i in range(points.shape[0]):
            lx, ly = float(points[i, 0]), float(points[i, 1])
            out[i, 0] = ref_cx + c * lx - s * ly
            out[i, 1] = ref_cy + s * lx + c * ly
        return out.astype(np.float32)

    def _project_if_needed(self, points: Iterable[Iterable[float]]) -> List[List[float]]:
        rows = [[float(v) for v in list(point)[:2]] for point in points]
        if self.coordinate_frame == "ground_plane":
            assert self.projector is not None
            return self.projector.project_points(rows)
        return rows

    @staticmethod
    def _pixel_to_last_agent(points: Iterable[Iterable[float]], last: TrackObservation) -> List[List[float]]:
        ref_cx, ref_cy, ref_h = float(last.center_x), float(last.center_y), float(last.angle)
        c, s = math.cos(ref_h), math.sin(ref_h)
        rows = []
        for point in points:
            x, y = [float(v) for v in list(point)[:2]]
            dx, dy = x - ref_cx, y - ref_cy
            rows.append([c * dx + s * dy, -s * dx + c * dy])
        return rows

    def _history_points_for_output(self, points: Iterable[Iterable[float]], last: TrackObservation) -> List[List[float]]:
        if self.coordinate_frame == "ground_plane":
            return self._project_if_needed(points)
        if self.coordinate_frame == "agent_centric":
            return self._pixel_to_last_agent(points, last)
        return self._project_if_needed(points)

    def _resolve_device(self, requested: str) -> tuple[Any, str]:
        return PredictionModelRuntime.resolve_device(self.torch, requested)


def write_predictions_jsonl(path: str | Path, predictions: Iterable[TrajectoryPrediction]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fp:
        for prediction in predictions:
            fp.write(json.dumps(prediction.to_dict(), ensure_ascii=False) + "\n")
