from __future__ import annotations

import queue
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Mapping

from src.data.structures import FrameDetections


@dataclass(frozen=True, slots=True)
class _Command:
    kind: str
    stream_id: str
    payload: FrameDetections | None
    future: Future[Any]


class QueuedPredictionAdapter:
    """Single-worker reference queue with ordered reset/remove and drain-close semantics."""

    def __init__(self, service: Any, *, max_queue_size: int = 128) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be positive")
        self._service = service
        self._queue: queue.Queue[_Command | object] = queue.Queue(maxsize=max_queue_size)
        self._sentinel = object()
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._state = "new"
        self._worker: threading.Thread | None = None
        self._submitted = 0
        self._completed = 0
        self._failed = 0
        self._rejected = 0
        self._close_error: BaseException | None = None

    def start(self) -> None:
        with self._lock:
            if self._state != "new":
                raise RuntimeError(f"adapter cannot start from state {self._state}")
            self._state = "open"
            self._worker = threading.Thread(
                target=self._run,
                name="i-predictor-upstream-adapter",
                daemon=False,
            )
            self._worker.start()

    def submit(
        self, stream_id: str, frame: FrameDetections | Mapping[str, Any]
    ) -> Future[Any]:
        normalized = self._stream_id(stream_id)
        item = frame if isinstance(frame, FrameDetections) else FrameDetections.from_dict(dict(frame))
        return self._enqueue("update", normalized, item)

    def reset_stream(self, stream_id: str) -> Future[Any]:
        return self._enqueue("reset", self._stream_id(stream_id), None)

    def remove_stream(self, stream_id: str) -> Future[Any]:
        return self._enqueue("remove", self._stream_id(stream_id), None)

    def _enqueue(
        self, kind: str, stream_id: str, payload: FrameDetections | None
    ) -> Future[Any]:
        future: Future[Any] = Future()
        with self._lock:
            if self._state != "open":
                self._rejected += 1
                raise RuntimeError(f"adapter is closed for new commands (state={self._state})")
            try:
                self._queue.put_nowait(_Command(kind, stream_id, payload, future))
            except queue.Full:
                self._rejected += 1
                raise
            self._submitted += 1
        return future

    def close(self) -> None:
        direct_close = False
        with self._lock:
            if self._state == "closed":
                if self._close_error is not None:
                    raise RuntimeError("adapter service close failed") from self._close_error
                return
            if self._state == "new":
                self._state = "closing"
                direct_close = True
            elif self._state == "open":
                self._state = "closing"
            elif self._state != "closing":
                raise RuntimeError(f"invalid adapter state: {self._state}")
        if direct_close:
            try:
                self._service.close()
            except BaseException as exc:
                self._close_error = exc
            finally:
                with self._lock:
                    self._state = "closed"
                self._closed.set()
        else:
            self._queue.put(self._sentinel)
            self._closed.wait()
            worker = self._worker
            if worker is not None:
                worker.join()
        if self._close_error is not None:
            raise RuntimeError("adapter service close failed") from self._close_error

    def snapshot(self) -> dict[str, int | str]:
        with self._lock:
            return {
                "state": self._state,
                "queued_commands": self._queue.qsize(),
                "submitted_commands": self._submitted,
                "completed_commands": self._completed,
                "failed_commands": self._failed,
                "rejected_commands": self._rejected,
                "worker_count": int(self._worker is not None and self._worker.is_alive()),
            }

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                try:
                    if item is self._sentinel:
                        break
                    assert isinstance(item, _Command)
                    try:
                        if item.kind == "update":
                            assert item.payload is not None
                            result = self._service.update(item.stream_id, item.payload)
                        elif item.kind == "reset":
                            result = self._service.reset_stream(item.stream_id)
                        elif item.kind == "remove":
                            result = self._service.remove_stream(item.stream_id)
                        else:  # pragma: no cover - commands are internal and closed over.
                            raise RuntimeError(f"unknown adapter command: {item.kind}")
                    except BaseException as exc:
                        with self._lock:
                            self._failed += 1
                        item.future.set_exception(exc)
                    else:
                        with self._lock:
                            self._completed += 1
                        item.future.set_result(result)
                finally:
                    self._queue.task_done()
            try:
                self._service.close()
            except BaseException as exc:
                self._close_error = exc
        finally:
            with self._lock:
                self._state = "closed"
            self._closed.set()

    @staticmethod
    def _stream_id(value: str) -> str:
        normalized = str(value).strip()
        if not normalized:
            raise ValueError("stream_id must be a nonempty string")
        return normalized
