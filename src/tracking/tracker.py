from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Deque, Dict, Iterable, List, Literal

from src.data.structures import DetectionObservation, FrameDetections, TrackObservation


def _iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / max(union, 1e-6)


def _intersection_area(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    return inter_w * inter_h


def _bbox_area(box: List[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _bbox_area_ratio(box: List[float], image_size: List[int]) -> float:
    width = max(1.0, float(image_size[0] if image_size else 0))
    height = max(1.0, float(image_size[1] if len(image_size) > 1 else 0))
    return float(_bbox_area(box) / max(width * height, 1.0))


def _center_distance(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    acx, acy = (ax1 + ax2) * 0.5, (ay1 + ay2) * 0.5
    bcx, bcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
    return math.hypot(acx - bcx, acy - bcy)


def _bbox_scale_ratio(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    aw, ah = max(1e-6, ax2 - ax1), max(1e-6, ay2 - ay1)
    bw, bh = max(1e-6, bx2 - bx1), max(1e-6, by2 - by1)
    return max(aw / bw, bw / aw, ah / bh, bh / ah)


def _crowding_overlap_ratio(detections: List[DetectionObservation], idx: int) -> float:
    """Share of this bbox area covered by intersections with other detections (proxy for crowd / partial overlap)."""
    if idx < 0 or idx >= len(detections) or len(detections) <= 1:
        return 0.0
    box = detections[idx].bbox
    area = _bbox_area(box)
    if area <= 1e-6:
        return 0.0
    total_inter = 0.0
    for j, other in enumerate(detections):
        if j == idx:
            continue
        total_inter += _intersection_area(box, other.bbox)
    return float(min(1.0, total_inter / area))


def _quality_features(
    item: DetectionObservation,
    *,
    frame_overlap_proxy: float = 0.0,
    track_age: int = 1,
    max_history: int = 16,
    track_miss_streak: int = 0,
    track_miss_streak_ratio: float = 0.0,
    velocity_x: float = 0.0,
    velocity_y: float = 0.0,
    prev_velocity_x: float = 0.0,
    prev_velocity_y: float = 0.0,
    bbox_area_ratio: float = 0.0,
    association_score: float = 1.0,
    predicted_center_error: float = 0.0,
    tracker_type: str = "simple_iou",
) -> Dict[str, float]:
    from_detector = float(item.occlusion_score or 0.0)
    occ = max(from_detector, float(frame_overlap_proxy), float(track_miss_streak_ratio))
    speed_norm = math.hypot(float(velocity_x), float(velocity_y))
    velocity_delta_norm = math.hypot(
        float(velocity_x) - float(prev_velocity_x),
        float(velocity_y) - float(prev_velocity_y),
    )
    track_age_norm = min(1.0, float(max(1, track_age)) / float(max(1, max_history)))
    quality = {
        "confidence": float(item.confidence),
        "rgb_brightness": float(item.rgb_brightness or 0.0),
        "thermal_contrast": float(item.thermal_contrast or 0.0),
        "occlusion_score": occ,
        "crowding_overlap": float(frame_overlap_proxy),
        "track_age": float(track_age),
        "track_age_norm": track_age_norm,
        "track_miss_streak": float(track_miss_streak),
        "track_miss_streak_ratio": float(track_miss_streak_ratio),
        "bbox_area_ratio": float(bbox_area_ratio),
        "speed_norm": speed_norm,
        "velocity_delta_norm": velocity_delta_norm,
        "velocity_smoothness": 1.0 / (1.0 + velocity_delta_norm),
        "association_score": float(association_score),
        "predicted_center_error": float(predicted_center_error),
    }
    quality["modality_quality"] = 0.5 * quality["rgb_brightness"] + 0.5 * quality["thermal_contrast"]
    quality["tracker_is_sort_like"] = 1.0 if tracker_type == "sort_like" else 0.0
    return quality


@dataclass(slots=True)
class TrackState:
    track_id: int
    class_id: int
    class_name: str
    last_bbox: List[float]
    last_frame_index: int
    last_timestamp: float
    age: int = 0
    missed_frames: int = 0
    history: Deque[TrackObservation] = field(default_factory=deque, repr=False)

    def append(self, observation: TrackObservation, max_history: int) -> None:
        self.last_bbox = list(observation.bbox)
        self.last_frame_index = int(observation.frame_index)
        self.last_timestamp = float(observation.frame_timestamp)
        self.age += 1
        self.missed_frames = 0
        self.history.append(observation)
        while len(self.history) > max_history:
            self.history.popleft()

    def mark_missed(self) -> None:
        self.missed_frames += 1

    def recent_observations(self) -> List[TrackObservation]:
        return list(self.history)


class SimpleTrackManager:
    """Lightweight tracking-by-detection baseline for i-predictor."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_missed_frames: int = 6,
        max_history: int = 16,
        center_fallback_distance: float = 0.0,
        center_fallback_min_iou: float = 0.0,
        center_fallback_max_speed: float = 0.0,
        center_fallback_max_scale_ratio: float = 0.0,
        center_fallback_min_velocity_cosine: float = -1.0,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_missed_frames = int(max_missed_frames)
        self.max_history = int(max_history)
        self.center_fallback_distance = float(center_fallback_distance)
        self.center_fallback_min_iou = float(center_fallback_min_iou)
        self.center_fallback_max_speed = float(center_fallback_max_speed)
        self.center_fallback_max_scale_ratio = float(center_fallback_max_scale_ratio)
        self.center_fallback_min_velocity_cosine = float(center_fallback_min_velocity_cosine)
        self._current_timestamp = 0.0
        self._next_track_id = 1
        self._tracks: Dict[int, TrackState] = {}
        self._association_scores: Dict[int, float] = {}
        self._association_center_fallback: Dict[int, float] = {}
        self._association_center_speed: Dict[int, float] = {}
        self._association_scale_ratio: Dict[int, float] = {}
        self._association_velocity_cosine: Dict[int, float] = {}

    def reset(self) -> None:
        self._next_track_id = 1
        self._tracks.clear()
        self._association_scores = {}
        self._association_center_fallback = {}
        self._association_center_speed = {}
        self._association_scale_ratio = {}
        self._association_velocity_cosine = {}

    def active_tracks(self) -> Dict[int, TrackState]:
        return dict(self._tracks)

    def update(self, frame: FrameDetections) -> List[TrackObservation]:
        self._current_timestamp = float(frame.frame_timestamp)
        detections = list(frame.detections)
        crowding = [_crowding_overlap_ratio(detections, i) for i in range(len(detections))]
        active_ids = set(self._tracks)
        matches = self._associate(detections)
        observations: List[TrackObservation] = []

        matched_track_ids = set()
        matched_detection_ids = set()
        for track_id, detection_index in matches.items():
            matched_track_ids.add(track_id)
            matched_detection_ids.add(detection_index)
            track = self._tracks[track_id]
            detection = detections[detection_index]
            overlap_proxy = crowding[detection_index] if crowding else 0.0
            miss_ratio = min(1.0, float(track.missed_frames) / float(max(1, self.max_missed_frames)))
            observation = self._build_observation(track, detection, frame, overlap_proxy, miss_ratio)
            track.append(observation, max_history=self.max_history)
            observations.append(observation)

        for idx, detection in enumerate(detections):
            if idx in matched_detection_ids:
                continue
            track_id = self._allocate_track_id()
            overlap_proxy = crowding[idx] if crowding else 0.0
            observation = self._build_new_observation(track_id, detection, frame, overlap_proxy)
            track = TrackState(
                track_id=track_id,
                class_id=observation.class_id,
                class_name=observation.class_name,
                last_bbox=list(observation.bbox),
                last_frame_index=observation.frame_index,
                last_timestamp=observation.frame_timestamp,
            )
            track.append(observation, max_history=self.max_history)
            self._tracks[track_id] = track
            observations.append(observation)

        for track_id in active_ids - matched_track_ids:
            track = self._tracks.get(track_id)
            if track is None:
                continue
            track.mark_missed()

        self._tracks = {
            track_id: track
            for track_id, track in self._tracks.items()
            if track.missed_frames <= self.max_missed_frames
        }
        observations.sort(key=lambda item: item.track_id)
        return observations

    def export_track_windows(self, history_size: int, future_size: int = 0) -> Iterable[List[TrackObservation]]:
        min_length = int(history_size) + int(future_size)
        for track in self._tracks.values():
            history = track.recent_observations()
            if len(history) < min_length:
                continue
            yield history[-min_length:]

    def _associate(self, detections: List[DetectionObservation]) -> Dict[int, int]:
        self._association_scores = {}
        self._association_center_fallback = {}
        self._association_center_speed = {}
        self._association_scale_ratio = {}
        self._association_velocity_cosine = {}
        matches: Dict[int, int] = {}
        assigned_detections = set()
        scored_pairs: List[tuple[float, float, float, int, int]] = []
        for track_id, track in self._tracks.items():
            for detection_index, detection in enumerate(detections):
                if detection.class_id != track.class_id:
                    continue
                iou_score = _iou(track.last_bbox, detection.bbox)
                if iou_score >= self.iou_threshold:
                    scored_pairs.append((2.0 + iou_score, iou_score, 0.0, track_id, detection_index))
                    continue
                if self.center_fallback_distance <= 0:
                    continue
                if iou_score < self.center_fallback_min_iou:
                    continue
                distance = _center_distance(track.last_bbox, detection.bbox)
                if distance > self.center_fallback_distance:
                    continue
                dt = max(float(self._current_timestamp) - float(track.last_timestamp), 1e-6)
                center_speed = distance / dt
                if self.center_fallback_max_speed > 0 and center_speed > self.center_fallback_max_speed:
                    continue
                scale_ratio = _bbox_scale_ratio(track.last_bbox, detection.bbox)
                if self.center_fallback_max_scale_ratio > 0 and scale_ratio > self.center_fallback_max_scale_ratio:
                    continue
                velocity_cosine = self._fallback_velocity_cosine(track, detection, dt)
                if (
                    self.center_fallback_min_velocity_cosine > -1.0
                    and velocity_cosine < self.center_fallback_min_velocity_cosine
                ):
                    continue
                fallback_score = 1.0 - distance / max(self.center_fallback_distance, 1e-6)
                scored_pairs.append((1.0 + fallback_score, fallback_score, 1.0, track_id, detection_index))
        scored_pairs.sort(reverse=True)
        for _, association_score, used_center_fallback, track_id, detection_index in scored_pairs:
            if track_id in matches or detection_index in assigned_detections:
                continue
            matches[track_id] = detection_index
            assigned_detections.add(detection_index)
            self._association_scores[track_id] = float(association_score)
            self._association_center_fallback[track_id] = float(used_center_fallback)
            track = self._tracks[track_id]
            detection = detections[detection_index]
            self._association_center_speed[track_id] = (
                _center_distance(track.last_bbox, detection.bbox)
                / max(float(self._current_timestamp) - float(track.last_timestamp), 1e-6)
            )
            self._association_scale_ratio[track_id] = _bbox_scale_ratio(track.last_bbox, detection.bbox)
            self._association_velocity_cosine[track_id] = self._fallback_velocity_cosine(
                track,
                detection,
                max(float(self._current_timestamp) - float(track.last_timestamp), 1e-6),
            )
        return matches

    @staticmethod
    def _fallback_velocity_cosine(track: TrackState, detection: DetectionObservation, dt: float) -> float:
        if not track.history:
            return 1.0
        prev = track.history[-1]
        prev_vx, prev_vy = float(prev.velocity_x), float(prev.velocity_y)
        prev_norm = math.hypot(prev_vx, prev_vy)
        if prev_norm <= 1e-6:
            return 1.0
        cand_vx = (float(detection.center_x or 0.0) - float(prev.center_x)) / max(float(dt), 1e-6)
        cand_vy = (float(detection.center_y or 0.0) - float(prev.center_y)) / max(float(dt), 1e-6)
        cand_norm = math.hypot(cand_vx, cand_vy)
        if cand_norm <= 1e-6:
            return 1.0
        return float((prev_vx * cand_vx + prev_vy * cand_vy) / max(prev_norm * cand_norm, 1e-6))

    def _allocate_track_id(self) -> int:
        track_id = self._next_track_id
        self._next_track_id += 1
        return track_id

    def _build_new_observation(
        self,
        track_id: int,
        detection: DetectionObservation,
        frame: FrameDetections,
        frame_overlap_proxy: float,
    ) -> TrackObservation:
        return TrackObservation(
            track_id=track_id,
            frame_index=frame.frame_index,
            frame_timestamp=frame.frame_timestamp,
            center_x=float(detection.center_x or 0.0),
            center_y=float(detection.center_y or 0.0),
            velocity_x=0.0,
            velocity_y=0.0,
            width=float(detection.width or 0.0),
            height=float(detection.height or 0.0),
            angle=float(detection.angle),
            confidence=float(detection.confidence),
            class_id=int(detection.class_id),
            class_name=detection.class_name,
            bbox=list(detection.bbox),
            quality=_quality_features(
                detection,
                frame_overlap_proxy=frame_overlap_proxy,
                track_age=1,
                max_history=self.max_history,
                track_miss_streak=0,
                track_miss_streak_ratio=0.0,
                velocity_x=0.0,
                velocity_y=0.0,
                bbox_area_ratio=_bbox_area_ratio(detection.bbox, frame.image_size),
                association_score=1.0,
                predicted_center_error=0.0,
                tracker_type="simple_iou",
            ),
        )

    def _build_observation(
        self,
        track: TrackState,
        detection: DetectionObservation,
        frame: FrameDetections,
        frame_overlap_proxy: float,
        track_miss_streak_ratio: float,
    ) -> TrackObservation:
        center_x = float(detection.center_x or 0.0)
        center_y = float(detection.center_y or 0.0)
        prev = track.history[-1] if track.history else None
        dt = max(float(frame.frame_timestamp - track.last_timestamp), 1e-6)
        velocity_x = 0.0 if prev is None else (center_x - prev.center_x) / dt
        velocity_y = 0.0 if prev is None else (center_y - prev.center_y) / dt
        prev_velocity_x = 0.0 if prev is None else float(prev.velocity_x)
        prev_velocity_y = 0.0 if prev is None else float(prev.velocity_y)
        observation = TrackObservation(
            track_id=track.track_id,
            frame_index=frame.frame_index,
            frame_timestamp=frame.frame_timestamp,
            center_x=center_x,
            center_y=center_y,
            velocity_x=velocity_x,
            velocity_y=velocity_y,
            width=float(detection.width or 0.0),
            height=float(detection.height or 0.0),
            angle=float(detection.angle),
            confidence=float(detection.confidence),
            class_id=int(detection.class_id),
            class_name=detection.class_name,
            bbox=list(detection.bbox),
            quality=_quality_features(
                detection,
                frame_overlap_proxy=frame_overlap_proxy,
                track_age=track.age + 1,
                max_history=self.max_history,
                track_miss_streak=track.missed_frames,
                track_miss_streak_ratio=track_miss_streak_ratio,
                velocity_x=velocity_x,
                velocity_y=velocity_y,
                prev_velocity_x=prev_velocity_x,
                prev_velocity_y=prev_velocity_y,
                bbox_area_ratio=_bbox_area_ratio(detection.bbox, frame.image_size),
                association_score=float(self._association_scores.get(track.track_id, _iou(track.last_bbox, detection.bbox))),
                predicted_center_error=0.0,
                tracker_type="simple_iou",
            ),
        )
        observation.quality["association_center_fallback"] = float(
            self._association_center_fallback.get(track.track_id, 0.0)
        )
        observation.quality["association_center_speed"] = float(
            self._association_center_speed.get(track.track_id, 0.0)
        )
        observation.quality["association_scale_ratio"] = float(
            self._association_scale_ratio.get(track.track_id, 1.0)
        )
        observation.quality["association_velocity_cosine"] = float(
            self._association_velocity_cosine.get(track.track_id, 1.0)
        )
        return observation


class SortLikeTrackManager(SimpleTrackManager):
    """SORT-inspired tracker with constant-velocity prediction and two-stage association.

    This remains dependency-free and intentionally conservative: it uses the same
    TrackObservation schema as SimpleTrackManager, but associates detections to a
    predicted bbox instead of the last bbox and lets lower-confidence detections
    recover unmatched high-confidence tracks in a second pass.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_missed_frames: int = 8,
        max_history: int = 32,
        *,
        second_stage_iou_threshold: float = 0.15,
        high_confidence_threshold: float = 0.5,
        max_center_distance: float = 180.0,
    ) -> None:
        super().__init__(
            iou_threshold=iou_threshold,
            max_missed_frames=max_missed_frames,
            max_history=max_history,
        )
        self.second_stage_iou_threshold = float(second_stage_iou_threshold)
        self.high_confidence_threshold = float(high_confidence_threshold)
        self.max_center_distance = float(max_center_distance)
        self._current_timestamp = 0.0
        self._association_scores: Dict[int, float] = {}
        self._prediction_errors: Dict[int, float] = {}

    def update(self, frame: FrameDetections) -> List[TrackObservation]:
        self._current_timestamp = float(frame.frame_timestamp)
        self._association_scores = {}
        self._prediction_errors = {}
        return super().update(frame)

    def _associate(self, detections: List[DetectionObservation]) -> Dict[int, int]:
        matches: Dict[int, int] = {}
        assigned_detections = set()
        unmatched_tracks = set(self._tracks)

        high_indices = [
            i for i, det in enumerate(detections)
            if float(det.confidence) >= self.high_confidence_threshold
        ]
        low_indices = [
            i for i, det in enumerate(detections)
            if float(det.confidence) < self.high_confidence_threshold
        ]

        self._greedy_stage(
            detections=detections,
            candidate_tracks=unmatched_tracks,
            candidate_detections=high_indices,
            min_iou=self.iou_threshold,
            matches=matches,
            assigned_detections=assigned_detections,
        )
        unmatched_tracks = set(self._tracks) - set(matches)
        self._greedy_stage(
            detections=detections,
            candidate_tracks=unmatched_tracks,
            candidate_detections=low_indices,
            min_iou=self.second_stage_iou_threshold,
            matches=matches,
            assigned_detections=assigned_detections,
        )
        return matches

    def _greedy_stage(
        self,
        *,
        detections: List[DetectionObservation],
        candidate_tracks: set[int],
        candidate_detections: List[int],
        min_iou: float,
        matches: Dict[int, int],
        assigned_detections: set[int],
    ) -> None:
        scored_pairs: List[tuple[float, int, int, float]] = []
        for track_id in sorted(candidate_tracks):
            track = self._tracks[track_id]
            predicted = self._predict_bbox(track)
            for detection_index in candidate_detections:
                if detection_index in assigned_detections:
                    continue
                detection = detections[detection_index]
                if detection.class_id != track.class_id:
                    continue
                score = _iou(predicted, detection.bbox)
                center_error = self._center_distance(predicted, detection.bbox)
                if score < min_iou:
                    continue
                if center_error > self.max_center_distance:
                    continue
                scored_pairs.append((score, track_id, detection_index, center_error))
        scored_pairs.sort(reverse=True)
        for score, track_id, detection_index, center_error in scored_pairs:
            if track_id in matches or detection_index in assigned_detections:
                continue
            matches[track_id] = detection_index
            assigned_detections.add(detection_index)
            self._association_scores[track_id] = float(score)
            self._prediction_errors[track_id] = float(center_error)

    def _predict_bbox(self, track: TrackState) -> List[float]:
        if not track.history:
            return list(track.last_bbox)
        last = track.history[-1]
        dt = max(0.0, float(self._current_timestamp) - float(track.last_timestamp))
        cx = float(last.center_x) + float(last.velocity_x) * dt
        cy = float(last.center_y) + float(last.velocity_y) * dt
        half_w = max(1.0, float(last.width)) * 0.5
        half_h = max(1.0, float(last.height)) * 0.5
        return [cx - half_w, cy - half_h, cx + half_w, cy + half_h]

    @staticmethod
    def _center_distance(box_a: List[float], box_b: List[float]) -> float:
        return _center_distance(box_a, box_b)

    def _build_new_observation(
        self,
        track_id: int,
        detection: DetectionObservation,
        frame: FrameDetections,
        frame_overlap_proxy: float,
    ) -> TrackObservation:
        observation = super()._build_new_observation(track_id, detection, frame, frame_overlap_proxy)
        observation.quality["tracker_is_sort_like"] = 1.0
        return observation

    def _build_observation(
        self,
        track: TrackState,
        detection: DetectionObservation,
        frame: FrameDetections,
        frame_overlap_proxy: float,
        track_miss_streak_ratio: float,
    ) -> TrackObservation:
        observation = super()._build_observation(
            track=track,
            detection=detection,
            frame=frame,
            frame_overlap_proxy=frame_overlap_proxy,
            track_miss_streak_ratio=track_miss_streak_ratio,
        )
        observation.quality["association_score"] = float(self._association_scores.get(track.track_id, 0.0))
        observation.quality["predicted_center_error"] = float(self._prediction_errors.get(track.track_id, 0.0))
        observation.quality["tracker_is_sort_like"] = 1.0
        return observation


TrackerType = Literal["simple_iou", "sort_like", "byte_track"]


def normalize_tracker_type(tracker_type: str | None) -> TrackerType:
    normalized = (tracker_type or "simple_iou").strip().lower().replace("-", "_")
    if normalized in {"simple", "iou", "simple_iou"}:
        return "simple_iou"
    if normalized in {"sort", "sort_like", "sortlike"}:
        return "sort_like"
    if normalized in {"byte", "byte_track", "bytetrack"}:
        return "byte_track"
    raise ValueError("tracker_type must be one of: simple_iou, sort_like, byte_track")


def build_track_manager(
    *,
    tracker_type: str | None = "simple_iou",
    iou_threshold: float = 0.3,
    max_missed_frames: int = 6,
    max_history: int = 16,
    second_stage_iou_threshold: float = 0.15,
    high_confidence_threshold: float = 0.5,
    max_center_distance: float = 180.0,
    center_fallback_distance: float = 0.0,
    center_fallback_min_iou: float = 0.0,
    center_fallback_max_speed: float = 0.0,
    center_fallback_max_scale_ratio: float = 0.0,
    center_fallback_min_velocity_cosine: float = -1.0,
    byte_track_frame_rate: int = 30,
    byte_track_high_threshold: float = 0.25,
    byte_track_low_threshold: float = 0.10,
    byte_track_new_track_threshold: float = 0.25,
    byte_track_buffer: int = 30,
    byte_track_match_threshold: float = 0.80,
    byte_track_fuse_score: bool = True,
) -> SimpleTrackManager:
    normalized = normalize_tracker_type(tracker_type)
    if normalized == "simple_iou":
        return SimpleTrackManager(
            iou_threshold=iou_threshold,
            max_missed_frames=max_missed_frames,
            max_history=max_history,
            center_fallback_distance=center_fallback_distance,
            center_fallback_min_iou=center_fallback_min_iou,
            center_fallback_max_speed=center_fallback_max_speed,
            center_fallback_max_scale_ratio=center_fallback_max_scale_ratio,
            center_fallback_min_velocity_cosine=center_fallback_min_velocity_cosine,
        )
    if normalized == "sort_like":
        return SortLikeTrackManager(
            iou_threshold=iou_threshold,
            max_missed_frames=max_missed_frames,
            max_history=max_history,
            second_stage_iou_threshold=second_stage_iou_threshold,
            high_confidence_threshold=high_confidence_threshold,
            max_center_distance=max_center_distance,
        )
    from src.tracking.byte_track import ByteTrackManager

    return ByteTrackManager(
        max_history=max_history,
        frame_rate=byte_track_frame_rate,
        track_high_threshold=byte_track_high_threshold,
        track_low_threshold=byte_track_low_threshold,
        new_track_threshold=byte_track_new_track_threshold,
        track_buffer=byte_track_buffer,
        match_threshold=byte_track_match_threshold,
        fuse_score=byte_track_fuse_score,
    )
