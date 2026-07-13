from __future__ import annotations

import re
import sys
from argparse import Namespace
from importlib import metadata
from typing import Any, Dict, List

import numpy as np

from src.data.structures import DetectionObservation, FrameDetections, TrackObservation
from src.tracking.tracker import (
    SimpleTrackManager,
    TrackState,
    _crowding_overlap_ratio,
    _iou,
)


BYTE_TRACK_ADAPTER_VERSION = "ultralytics_instance_scoped_ids_v2"
BYTE_TRACK_INSTANCE_SCOPED_IDS = True
LAP_MIN_VERSION = "0.5.12"


def _installed_package_version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"ByteTrack formal runtime package is not installed: {package}"
        ) from exc


def _numeric_release(version: str) -> tuple[tuple[int, ...], bool]:
    match = re.fullmatch(
        r"""
        \s*[vV]?
        (?P<release>\d+(?:\.\d+)*)
        (?P<prerelease>
            (?:[-_.]?(?:alpha|beta|preview|pre|rc|a|b)\d+)?
        )
        (?P<postrelease>(?:[-_.]?post\d+)?)
        (?P<devrelease>(?:[-_.]?dev\d+)?)
        (?P<local>(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?)
        \s*
        """,
        version,
        flags=re.IGNORECASE | re.VERBOSE,
    )
    if match is None:
        raise RuntimeError(f"invalid package version: {version!r}")
    release = tuple(int(part) for part in match.group("release").split("."))
    is_prerelease = bool(
        match.group("prerelease") or match.group("devrelease")
    )
    return release, is_prerelease


def _release_at_least(version: str, minimum: str) -> bool:
    release, is_prerelease = _numeric_release(version)
    minimum_release, _ = _numeric_release(minimum)
    width = max(len(release), len(minimum_release))
    normalized = release + (0,) * (width - len(release))
    normalized_minimum = minimum_release + (0,) * (width - len(minimum_release))
    if normalized != normalized_minimum:
        return normalized > normalized_minimum
    return not is_prerelease


def get_byte_track_contract() -> dict[str, object]:
    """Return the concrete runtime contract owned by the ByteTrack adapter."""

    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if sys.implementation.name != "cpython" or python_version != "3.11":
        raise RuntimeError("ByteTrack formal runtime requires CPython 3.11")
    if BYTE_TRACK_INSTANCE_SCOPED_IDS is not True:
        raise RuntimeError("ByteTrack instance-scoped ID behavior is not enabled")
    backend_version = _installed_package_version("ultralytics")
    assignment_version = _installed_package_version("lap")
    if not _release_at_least(assignment_version, LAP_MIN_VERSION):
        raise RuntimeError(
            f"ByteTrack requires lap>={LAP_MIN_VERSION}; found {assignment_version}"
        )
    return {
        "python_version": python_version,
        "tracker_type": "byte_track",
        "adapter_version": BYTE_TRACK_ADAPTER_VERSION,
        "backend_package": "ultralytics",
        "backend_package_version": backend_version,
        "assignment_package": "lap",
        "assignment_package_version": assignment_version,
        "assignment_package_min_version": LAP_MIN_VERSION,
        "byte_track_instance_scoped_ids": BYTE_TRACK_INSTANCE_SCOPED_IDS,
    }


class ByteTrackManager(SimpleTrackManager):
    """Adapt Ultralytics ByteTrack to the repository TrackObservation schema."""

    backend_version = BYTE_TRACK_ADAPTER_VERSION

    def __init__(
        self,
        *,
        max_history: int = 16,
        frame_rate: int = 30,
        track_high_threshold: float = 0.25,
        track_low_threshold: float = 0.10,
        new_track_threshold: float = 0.25,
        track_buffer: int = 30,
        match_threshold: float = 0.80,
        fuse_score: bool = True,
    ) -> None:
        super().__init__(
            iou_threshold=0.0,
            max_missed_frames=track_buffer,
            max_history=max_history,
        )
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker
        except ImportError as exc:
            raise RuntimeError(
                "byte_track requires ultralytics and lap>=0.5.12; install requirements.txt"
            ) from exc

        class InstanceScopedBYTETracker(BYTETracker):
            """Keep Ultralytics' internal IDs local to one tracker instance."""

            def reset_id(self) -> None:
                self._instance_track_count = 0

            def _next_instance_id(self) -> int:
                self._instance_track_count += 1
                return self._instance_track_count

            def init_track(self, results, img=None):
                tracks = super().init_track(results, img)
                for track in tracks:
                    track.next_id = self._next_instance_id
                return tracks

        self.frame_rate = max(1, int(frame_rate))
        self.track_high_threshold = float(track_high_threshold)
        self.track_low_threshold = float(track_low_threshold)
        self.new_track_threshold = float(new_track_threshold)
        self.track_buffer = max(1, int(track_buffer))
        self.match_threshold = float(match_threshold)
        self.fuse_score = bool(fuse_score)
        self._byte_tracker_class = InstanceScopedBYTETracker
        self._byte_trackers: Dict[int, Any] = {}
        self._internal_to_project_id: Dict[tuple[int, int], int] = {}
        self._visible_track_ids: set[int] = set()

    def reset(self) -> None:
        super().reset()
        self._byte_trackers = {}
        self._internal_to_project_id = {}
        self._visible_track_ids = set()

    def active_tracks(self) -> Dict[int, TrackState]:
        return {
            track_id: track
            for track_id, track in self._tracks.items()
            if track_id in self._visible_track_ids
        }

    def update(self, frame: FrameDetections) -> List[TrackObservation]:
        self._current_timestamp = float(frame.frame_timestamp)
        detections = list(frame.detections)
        class_ids = sorted({int(item.class_id) for item in detections} | set(self._byte_trackers))
        records: List[tuple[int, np.ndarray, int | None, DetectionObservation]] = []
        active_ids: set[int] = set()
        retained_ids: set[int] = set()
        retained_keys: set[tuple[int, int]] = set()

        for class_id in class_ids:
            detection_indices = [
                index for index, detection in enumerate(detections)
                if int(detection.class_id) == class_id
            ]
            class_detections = [detections[index] for index in detection_indices]
            tracker = self._tracker_for_class(class_id)
            rows = tracker.update(self._to_boxes(frame, class_detections))
            matches = self._match_rows_to_detections(rows, class_detections)
            for row_index, row in enumerate(rows):
                internal_key = (class_id, int(row[4]))
                track_id = self._project_track_id(internal_key)
                local_detection_index = matches.get(row_index)
                detection_index = (
                    detection_indices[local_detection_index]
                    if local_detection_index is not None
                    else None
                )
                detection = (
                    detections[detection_index]
                    if detection_index is not None
                    else self._detection_from_row(row, class_detections)
                )
                records.append((track_id, row, detection_index, detection))
                active_ids.add(track_id)

            for internal_track in [*tracker.tracked_stracks, *tracker.lost_stracks]:
                internal_key = (class_id, int(internal_track.track_id))
                retained_keys.add(internal_key)
                project_id = self._internal_to_project_id.get(internal_key)
                if project_id is not None:
                    retained_ids.add(project_id)

        self._visible_track_ids = active_ids

        for track_id, track in list(self._tracks.items()):
            if track_id not in active_ids:
                track.mark_missed()

        crowding = [_crowding_overlap_ratio(detections, idx) for idx in range(len(detections))]
        observations: List[TrackObservation] = []
        for track_id, _row, detection_index, detection in records:
            overlap = crowding[detection_index] if detection_index is not None else 0.0
            track = self._tracks.get(track_id)
            if track is None:
                observation = self._build_new_observation(track_id, detection, frame, overlap)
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
            else:
                self._association_scores[track_id] = _iou(track.last_bbox, detection.bbox)
                miss_ratio = min(1.0, float(track.missed_frames) / float(self.track_buffer))
                observation = self._build_observation(
                    track,
                    detection,
                    frame,
                    overlap,
                    miss_ratio,
                )
                track.append(observation, max_history=self.max_history)
            observations.append(observation)

        for track_id in list(self._tracks):
            if track_id not in retained_ids:
                del self._tracks[track_id]
        for internal_key in list(self._internal_to_project_id):
            if internal_key not in retained_keys:
                del self._internal_to_project_id[internal_key]
        return observations

    def _tracker_for_class(self, class_id: int):
        tracker = self._byte_trackers.get(class_id)
        if tracker is not None:
            return tracker
        args = Namespace(
            track_high_thresh=self.track_high_threshold,
            track_low_thresh=self.track_low_threshold,
            new_track_thresh=self.new_track_threshold,
            track_buffer=self.track_buffer,
            match_thresh=self.match_threshold,
            fuse_score=self.fuse_score,
        )
        tracker = self._byte_tracker_class(args, frame_rate=self.frame_rate)
        self._byte_trackers[class_id] = tracker
        return tracker

    def _project_track_id(self, internal_key: tuple[int, int]) -> int:
        track_id = self._internal_to_project_id.get(internal_key)
        if track_id is None:
            track_id = self._allocate_track_id()
            self._internal_to_project_id[internal_key] = track_id
        return track_id

    @staticmethod
    def _to_boxes(frame: FrameDetections, detections: List[DetectionObservation]):
        from ultralytics.engine.results import Boxes

        data = np.asarray(
            [
                [*map(float, detection.bbox[:4]), float(detection.confidence), float(detection.class_id)]
                for detection in detections
            ],
            dtype=np.float32,
        )
        if not detections:
            data = np.empty((0, 6), dtype=np.float32)
        width = int(frame.image_size[0]) if frame.image_size else 1
        height = int(frame.image_size[1]) if len(frame.image_size) > 1 else 1
        return Boxes(data, orig_shape=(max(1, height), max(1, width)))

    @staticmethod
    def _match_rows_to_detections(
        rows: np.ndarray,
        detections: List[DetectionObservation],
    ) -> Dict[int, int]:
        candidates: List[tuple[float, int, int]] = []
        for row_index, row in enumerate(rows):
            class_id = int(row[6])
            for detection_index, detection in enumerate(detections):
                if int(detection.class_id) != class_id:
                    continue
                candidates.append((_iou(row[:4].tolist(), detection.bbox), row_index, detection_index))
        candidates.sort(reverse=True)
        matches: Dict[int, int] = {}
        used_detections: set[int] = set()
        for score, row_index, detection_index in candidates:
            if score <= 0.0 or row_index in matches or detection_index in used_detections:
                continue
            matches[row_index] = detection_index
            used_detections.add(detection_index)
        return matches

    @staticmethod
    def _detection_from_row(
        row: np.ndarray,
        detections: List[DetectionObservation],
    ) -> DetectionObservation:
        class_id = int(row[6])
        class_name = next(
            (item.class_name for item in detections if int(item.class_id) == class_id),
            str(class_id),
        )
        return DetectionObservation(
            bbox=[float(value) for value in row[:4]],
            confidence=float(row[5]),
            class_id=class_id,
            class_name=class_name,
        )

    def _build_new_observation(
        self,
        track_id: int,
        detection: DetectionObservation,
        frame: FrameDetections,
        frame_overlap_proxy: float,
    ) -> TrackObservation:
        observation = super()._build_new_observation(
            track_id,
            detection,
            frame,
            frame_overlap_proxy,
        )
        observation.quality["tracker_is_sort_like"] = 0.0
        observation.quality["tracker_is_byte_track"] = 1.0
        observation.quality["byte_track_instance_scoped_ids"] = 1.0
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
            track,
            detection,
            frame,
            frame_overlap_proxy,
            track_miss_streak_ratio,
        )
        observation.quality["tracker_is_sort_like"] = 0.0
        observation.quality["tracker_is_byte_track"] = 1.0
        observation.quality["byte_track_instance_scoped_ids"] = 1.0
        return observation
