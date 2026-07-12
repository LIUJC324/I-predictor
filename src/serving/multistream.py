from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from src.data.structures import FrameDetections, TrajectoryPrediction
from src.serving.model_runtime import PredictionModelRuntime
from src.serving.pipeline import MotionPredictionPipeline, PredictionPipelineConfig
from src.serving.runtime import StreamInputError


class StreamCapacityError(RuntimeError):
    pass


class MultiStreamServiceClosedError(RuntimeError):
    pass


def _completed_event() -> threading.Event:
    event = threading.Event()
    event.set()
    return event


@dataclass(slots=True)
class MultiStreamServiceConfig:
    pipeline_config: PredictionPipelineConfig
    max_streams: int = 8
    idle_timeout_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.max_streams = int(self.max_streams)
        self.idle_timeout_seconds = float(self.idle_timeout_seconds)
        if self.max_streams <= 0:
            raise ValueError("max_streams must be > 0")
        if self.idle_timeout_seconds < 0.0:
            raise ValueError("idle_timeout_seconds must be >= 0")


@dataclass(slots=True)
class _StreamSlot:
    pipeline: Any
    lock: threading.RLock = field(default_factory=threading.RLock)
    turn_tail: threading.Event = field(default_factory=_completed_event)
    created_at: float = 0.0
    last_activity: float = 0.0
    in_flight: int = 0
    updates_received: int = 0
    successful_updates: int = 0
    failed_updates: int = 0
    predictions_emitted: int = 0
    quarantine_event: threading.Event = field(default_factory=threading.Event)
    quarantine_error: Exception | None = None


class MultiStreamPredictionService:
    """Route camera streams to isolated trackers backed by one shared model."""

    def __init__(
        self,
        config: MultiStreamServiceConfig,
        *,
        model_runtime: PredictionModelRuntime | None = None,
        pipeline_factory: Callable[..., Any] = MotionPredictionPipeline,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._clock = clock
        self._pipeline_factory = pipeline_factory
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._slots: dict[str, _StreamSlot] = {}
        self._state = "open"
        self._active_operations = 0
        self._close_wait_count = 0
        self._quiescing = False
        self._updates_received = 0
        self._successful_updates = 0
        self._failed_updates = 0
        self._predictions_emitted = 0
        self._streams_created = 0
        self._streams_evicted = 0
        self._streams_removed = 0
        self._failed_stream_initializations = 0
        self._capacity_rejections = 0
        self._max_active_streams = 0
        self.model_runtime = model_runtime or PredictionModelRuntime(
            checkpoint_path=config.pipeline_config.checkpoint_path,
            device=config.pipeline_config.device,
        )
        runtime_checkpoint = self.model_runtime.checkpoint_path.resolve()
        configured_checkpoint = config.pipeline_config.checkpoint_path.resolve()
        if runtime_checkpoint != configured_checkpoint:
            raise ValueError(
                f"model runtime checkpoint {runtime_checkpoint} does not match "
                f"service checkpoint {configured_checkpoint}"
            )

    def update(
        self,
        stream_id: str,
        frame: FrameDetections,
    ) -> list[TrajectoryPrediction]:
        normalized = self._normalize_stream_id(stream_id)
        now = float(self._clock())
        retired_slots: list[tuple[str, _StreamSlot]] = []
        operation_started = False
        slot: _StreamSlot | None = None
        predecessor: threading.Event | None = None
        completion: threading.Event | None = None
        try:
            with self._condition:
                self._begin_operation_locked()
                operation_started = True
                self._updates_received += 1
                slot = self._slots.get(normalized)
                if slot is None:
                    retired_slots = self._evict_idle_locked(now)
                    if len(self._slots) >= self.config.max_streams:
                        self._capacity_rejections += 1
                        raise StreamCapacityError(
                            "active stream limit reached: "
                            f"{len(self._slots)}/{self.config.max_streams}"
                        )
                    pipeline_config = replace(
                        self.config.pipeline_config,
                        metadata={
                            **dict(self.config.pipeline_config.metadata),
                            "stream_id": normalized,
                        },
                    )
                    pipeline = self._pipeline_factory(
                        pipeline_config,
                        model_runtime=self.model_runtime,
                    )
                    slot = _StreamSlot(
                        pipeline=pipeline,
                        created_at=now,
                        last_activity=now,
                    )
                    self._slots[normalized] = slot
                    self._streams_created += 1
                    self._max_active_streams = max(
                        self._max_active_streams,
                        len(self._slots),
                    )
                self._raise_if_slot_quarantined(slot, normalized)
                slot.updates_received += 1
                slot.last_activity = now
                predecessor, completion = self._begin_slot_turn_locked(slot)
        except Exception:
            for _, retired_slot in retired_slots:
                try:
                    self._reset_slot(retired_slot)
                except Exception:
                    pass
            if operation_started:
                with self._condition:
                    self._finish_operation_locked()
            raise

        if slot is None or predecessor is None or completion is None:
            with self._condition:
                self._finish_operation_locked()
            raise RuntimeError("stream turn was not initialized")

        cleanup_attempted = False
        try:
            reset_errors: list[Exception] = []
            for _, retired_slot in retired_slots:
                try:
                    self._reset_slot(retired_slot)
                except Exception as exc:
                    reset_errors.append(exc)
            if reset_errors:
                raise RuntimeError(
                    f"{len(reset_errors)} pipeline reset(s) failed during idle eviction"
                ) from reset_errors[0]

            predecessor.wait()
            with slot.lock:
                self._raise_if_slot_quarantined(slot, normalized)
                try:
                    predictions = slot.pipeline.update(frame)
                except StreamInputError:
                    raise
                except Exception as exc:
                    cleanup_attempted = True
                    self._reset_pipeline_after_failure_locked(slot, exc)
                    raise
            for prediction in predictions:
                if isinstance(prediction, TrajectoryPrediction):
                    prediction.metadata = {
                        **dict(prediction.metadata),
                        "stream_id": normalized,
                    }
            completed_at = float(self._clock())
        except Exception as exc:
            if (
                not isinstance(exc, StreamInputError)
                and not cleanup_attempted
                and not slot.quarantine_event.is_set()
            ):
                cleanup_attempted = True
                with slot.lock:
                    self._reset_pipeline_after_failure_locked(slot, exc)
            try:
                failed_at = float(self._clock())
            except Exception:
                failed_at = slot.last_activity
            with self._condition:
                slot.in_flight -= 1
                slot.failed_updates += 1
                slot.last_activity = failed_at
                self._failed_updates += 1
                if (
                    not isinstance(exc, StreamInputError)
                    and slot.successful_updates == 0
                    and slot.in_flight == 0
                    and self._slots.get(normalized) is slot
                ):
                    self._slots.pop(normalized)
                    self._failed_stream_initializations += 1
                elif (
                    slot.quarantine_event.is_set()
                    and slot.in_flight == 0
                    and self._slots.get(normalized) is slot
                ):
                    self._slots.pop(normalized)
            raise
        else:
            with self._condition:
                slot.in_flight -= 1
                slot.successful_updates += 1
                slot.predictions_emitted += len(predictions)
                slot.last_activity = completed_at
                self._successful_updates += 1
                self._predictions_emitted += len(predictions)
            return predictions
        finally:
            completion.set()
            with self._condition:
                self._finish_operation_locked()

    def reset_stream(self, stream_id: str) -> bool:
        normalized = self._normalize_stream_id(stream_id)
        operation_started = False
        slot: _StreamSlot | None = None
        predecessor: threading.Event | None = None
        completion: threading.Event | None = None
        turn_started = False
        try:
            with self._condition:
                self._begin_operation_locked()
                operation_started = True
                slot = self._slots.get(normalized)
                if slot is None:
                    return False
                self._raise_if_slot_quarantined(slot, normalized)
                predecessor, completion = self._begin_slot_turn_locked(slot)
                turn_started = True
            predecessor.wait()
            with slot.lock:
                self._raise_if_slot_quarantined(slot, normalized)
                try:
                    slot.pipeline.reset()
                except Exception as exc:
                    slot.quarantine_error = exc
                    slot.quarantine_event.set()
                    raise
            return True
        finally:
            if operation_started:
                if turn_started and slot is not None:
                    try:
                        finished_at = float(self._clock())
                    except Exception:
                        finished_at = slot.last_activity
                    with self._condition:
                        try:
                            slot.in_flight -= 1
                            slot.last_activity = finished_at
                            if (
                                slot.quarantine_event.is_set()
                                and slot.in_flight == 0
                                and self._slots.get(normalized) is slot
                            ):
                                self._slots.pop(normalized)
                                if slot.successful_updates == 0:
                                    self._failed_stream_initializations += 1
                        finally:
                            if completion is not None:
                                completion.set()
                            self._finish_operation_locked()
                else:
                    with self._condition:
                        self._finish_operation_locked()

    def remove_stream(self, stream_id: str) -> bool:
        normalized = self._normalize_stream_id(stream_id)
        operation_started = False
        retired_slot: _StreamSlot | None = None
        try:
            with self._condition:
                self._begin_operation_locked()
                operation_started = True
                slot = self._slots.get(normalized)
                if slot is None or slot.in_flight > 0:
                    return False
                retired_slot = self._slots.pop(normalized)
                self._streams_removed += 1
            self._reset_slot(retired_slot)
            return True
        finally:
            if operation_started:
                with self._condition:
                    self._finish_operation_locked()

    def evict_idle(self) -> list[str]:
        operation_started = False
        retired_slots: list[tuple[str, _StreamSlot]] = []
        try:
            with self._condition:
                self._begin_operation_locked()
                operation_started = True
                retired_slots = self._evict_idle_locked(float(self._clock()))
            reset_errors: list[Exception] = []
            for _, slot in retired_slots:
                try:
                    self._reset_slot(slot)
                except Exception as exc:
                    reset_errors.append(exc)
            if reset_errors:
                raise RuntimeError(
                    f"{len(reset_errors)} pipeline reset(s) failed during idle eviction"
                ) from reset_errors[0]
            return [stream_id for stream_id, _ in retired_slots]
        finally:
            if operation_started:
                with self._condition:
                    self._finish_operation_locked()

    def close(self) -> None:
        with self._condition:
            if self._state == "closed":
                return
            if self._state == "closing":
                self._close_wait_count += 1
                self._condition.wait_for(lambda: self._state == "closed")
                return
            self._state = "closing"
            self._condition.notify_all()
            self._condition.wait_for(lambda: not self._quiescing)
            if self._active_operations > 0:
                self._close_wait_count += 1
            self._condition.wait_for(lambda: self._active_operations == 0)
            slots = list(self._slots.values())

        reset_errors: list[Exception] = []
        try:
            for slot in slots:
                try:
                    self._reset_slot(slot)
                except Exception as exc:
                    reset_errors.append(exc)
        finally:
            with self._condition:
                self._streams_removed += len(self._slots)
                self._slots.clear()
                self._state = "closed"
                self._condition.notify_all()
        if reset_errors:
            raise RuntimeError(
                f"{len(reset_errors)} pipeline reset(s) failed during close"
            ) from reset_errors[0]

    def snapshot_quiescent(self) -> dict[str, Any]:
        started_at = float(self._clock())
        with self._condition:
            self._condition.wait_for(
                lambda: not self._quiescing or self._state != "open"
            )
            if self._state != "open":
                raise MultiStreamServiceClosedError(
                    f"multi-stream service is {self._state}"
                )
            self._quiescing = True
        try:
            with self._condition:
                self._condition.wait_for(lambda: self._active_operations == 0)
            return self._collect_snapshot(
                mode="quiescent",
                started_at=started_at,
            )
        finally:
            with self._condition:
                self._quiescing = False
                self._condition.notify_all()

    def runtime_stats(self) -> dict[str, Any]:
        return self._collect_snapshot(
            mode="live",
            started_at=float(self._clock()),
        )

    def _collect_snapshot(
        self,
        *,
        mode: str,
        started_at: float,
    ) -> dict[str, Any]:
        with self._lock:
            slots = list(self._slots.items())
            snapshot = self._service_snapshot_locked(slots)
        per_stream: dict[str, Any] = {}
        for stream_id, slot in slots:
            with slot.lock:
                pipeline_stats = dict(slot.pipeline.runtime_stats())
                per_stream[stream_id] = {
                    **pipeline_stats,
                    "created_at": slot.created_at,
                    "last_activity": slot.last_activity,
                    "in_flight": slot.in_flight,
                    "service_updates_received": slot.updates_received,
                    "service_successful_updates": slot.successful_updates,
                    "service_failed_updates": slot.failed_updates,
                    "service_predictions_emitted": slot.predictions_emitted,
                }
        runtime_snapshot = self.model_runtime.snapshot()
        service_runtime_instance_id = str(
            runtime_snapshot.get("runtime_instance_id") or ""
        ).strip()
        per_stream_runtime_instance_ids = {
            stream_id: str(stream_stats.get("runtime_instance_id") or "").strip()
            for stream_id, stream_stats in sorted(per_stream.items())
        }
        missing_runtime_instance_id_streams = sorted(
            stream_id
            for stream_id, runtime_instance_id in (
                per_stream_runtime_instance_ids.items()
            )
            if not runtime_instance_id
        )
        mismatched_runtime_instance_id_streams = sorted(
            stream_id
            for stream_id, runtime_instance_id in (
                per_stream_runtime_instance_ids.items()
            )
            if (
                service_runtime_instance_id
                and runtime_instance_id
                and runtime_instance_id != service_runtime_instance_id
            )
        )
        runtime_instance_ids = sorted(
            {
                runtime_instance_id
                for runtime_instance_id in (
                    service_runtime_instance_id,
                    *per_stream_runtime_instance_ids.values(),
                )
                if runtime_instance_id
            }
        )
        service_runtime_identity_missing = not service_runtime_instance_id
        return {
            **snapshot,
            "snapshot_mode": mode,
            "snapshot_started_at": started_at,
            "snapshot_finished_at": float(self._clock()),
            "runtime_instance_ids": runtime_instance_ids,
            "service_runtime_instance_id": service_runtime_instance_id,
            "per_stream_runtime_instance_ids": per_stream_runtime_instance_ids,
            "missing_runtime_instance_id_streams": (
                missing_runtime_instance_id_streams
            ),
            "mismatched_runtime_instance_id_streams": (
                mismatched_runtime_instance_id_streams
            ),
            "service_runtime_identity_missing": service_runtime_identity_missing,
            "runtime_identity_consistent": (
                not service_runtime_identity_missing
                and not missing_runtime_instance_id_streams
                and not mismatched_runtime_instance_id_streams
            ),
            "model_runtime": runtime_snapshot,
            "per_stream": per_stream,
        }

    def _service_snapshot_locked(
        self,
        slots: list[tuple[str, _StreamSlot]],
    ) -> dict[str, Any]:
        return {
            "closed": self._state == "closed",
            "service_state": self._state,
            "active_operations": self._active_operations,
            "close_wait_count": self._close_wait_count,
            "active_streams": len(slots),
            "stream_ids": sorted(stream_id for stream_id, _ in slots),
            "max_streams": self.config.max_streams,
            "idle_timeout_seconds": self.config.idle_timeout_seconds,
            "updates_received": self._updates_received,
            "successful_updates": self._successful_updates,
            "failed_updates": self._failed_updates,
            "predictions_emitted": self._predictions_emitted,
            "streams_created": self._streams_created,
            "streams_evicted": self._streams_evicted,
            "streams_removed": self._streams_removed,
            "failed_stream_initializations": self._failed_stream_initializations,
            "capacity_rejections": self._capacity_rejections,
            "max_active_streams": self._max_active_streams,
        }

    def _evict_idle_locked(self, now: float) -> list[tuple[str, _StreamSlot]]:
        timeout = self.config.idle_timeout_seconds
        if timeout <= 0.0:
            return []
        evicted = sorted(
            (
                (stream_id, slot)
                for stream_id, slot in self._slots.items()
                if slot.in_flight == 0 and now - slot.last_activity >= timeout
            ),
            key=lambda item: item[0],
        )
        for stream_id, _ in evicted:
            self._slots.pop(stream_id)
        self._streams_evicted += len(evicted)
        return evicted

    def _begin_operation_locked(self) -> None:
        while self._quiescing and self._state == "open":
            self._condition.wait()
        if self._state != "open":
            raise MultiStreamServiceClosedError(
                f"multi-stream service is {self._state}"
            )
        self._active_operations += 1

    def _finish_operation_locked(self) -> None:
        self._active_operations -= 1
        if self._active_operations < 0:
            raise RuntimeError("active operation count became negative")
        self._condition.notify_all()

    @staticmethod
    def _begin_slot_turn_locked(
        slot: _StreamSlot,
    ) -> tuple[threading.Event, threading.Event]:
        completion = threading.Event()
        predecessor = slot.turn_tail
        slot.turn_tail = completion
        slot.in_flight += 1
        return predecessor, completion

    @staticmethod
    def _reset_pipeline_after_failure_locked(
        slot: _StreamSlot,
        update_error: Exception,
    ) -> None:
        try:
            slot.pipeline.reset()
        except Exception as reset_error:
            slot.quarantine_error = reset_error
            slot.quarantine_event.set()
            update_error.add_note(
                "pipeline reset failed after update error: "
                f"{type(reset_error).__name__}: {reset_error}"
            )

    @staticmethod
    def _raise_if_slot_quarantined(slot: _StreamSlot, stream_id: str) -> None:
        if not slot.quarantine_event.is_set():
            return
        error = RuntimeError(
            f"stream {stream_id!r} pipeline is quarantined after reset failure"
        )
        if slot.quarantine_error is not None:
            raise error from slot.quarantine_error
        raise error

    @staticmethod
    def _reset_slot(slot: _StreamSlot) -> None:
        with slot.lock:
            slot.pipeline.reset()

    @staticmethod
    def _normalize_stream_id(stream_id: str) -> str:
        normalized = str(stream_id).strip()
        if not normalized:
            raise ValueError("stream_id must be non-empty")
        return normalized
