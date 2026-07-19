from __future__ import annotations

import threading
import unittest

from src.data.structures import FrameDetections


def frame(index: int) -> FrameDetections:
    return FrameDetections(
        session_id="camera-session",
        frame_index=index,
        frame_timestamp=index * 0.1,
        image_size=[1280, 720],
        model_version="upstream-fixture",
        detections=[],
    )


class FakeService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.fail_once = False
        self.block = threading.Event()
        self.block.set()

    def update(self, stream_id: str, item: FrameDetections):
        self.calls.append(("update", (stream_id, item.frame_index)))
        self.block.wait(timeout=2)
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("transient upstream frame failure")
        return [{"frame_index": item.frame_index}]

    def reset_stream(self, stream_id: str) -> bool:
        self.calls.append(("reset", stream_id))
        return True

    def remove_stream(self, stream_id: str) -> bool:
        self.calls.append(("remove", stream_id))
        return True

    def close(self) -> None:
        self.calls.append(("close", None))


class IntegrationAdapterTests(unittest.TestCase):
    def test_queue_preserves_update_reset_remove_and_drain_close_order(self) -> None:
        from src.integration import QueuedPredictionAdapter

        service = FakeService()
        adapter = QueuedPredictionAdapter(service, max_queue_size=8)
        adapter.start()
        update = adapter.submit("camera-a", frame(1).to_dict())
        reset = adapter.reset_stream("camera-a")
        remove = adapter.remove_stream("camera-a")
        adapter.close()
        self.assertEqual(update.result(), [{"frame_index": 1}])
        self.assertTrue(reset.result())
        self.assertTrue(remove.result())
        self.assertEqual(
            service.calls,
            [
                ("update", ("camera-a", 1)),
                ("reset", "camera-a"),
                ("remove", "camera-a"),
                ("close", None),
            ],
        )
        self.assertEqual(adapter.snapshot()["state"], "closed")
        with self.assertRaisesRegex(RuntimeError, "closed"):
            adapter.submit("camera-a", frame(2))

    def test_failed_frame_is_visible_and_same_frame_can_be_retried(self) -> None:
        from src.integration import QueuedPredictionAdapter

        service = FakeService()
        service.fail_once = True
        adapter = QueuedPredictionAdapter(service)
        adapter.start()
        failed = adapter.submit("camera-a", frame(4))
        with self.assertRaisesRegex(RuntimeError, "transient"):
            failed.result(timeout=2)
        retried = adapter.submit("camera-a", frame(4))
        self.assertEqual(retried.result(timeout=2), [{"frame_index": 4}])
        adapter.close()
        snapshot = adapter.snapshot()
        self.assertEqual(snapshot["failed_commands"], 1)
        self.assertEqual(snapshot["completed_commands"], 1)

    def test_close_waits_for_already_accepted_update(self) -> None:
        from src.integration import QueuedPredictionAdapter

        service = FakeService()
        service.block.clear()
        adapter = QueuedPredictionAdapter(service)
        adapter.start()
        pending = adapter.submit("camera-a", frame(7))
        closed = threading.Event()

        def close_adapter() -> None:
            adapter.close()
            closed.set()

        closer = threading.Thread(target=close_adapter)
        closer.start()
        self.assertFalse(closed.wait(timeout=0.05))
        service.block.set()
        self.assertEqual(pending.result(timeout=2), [{"frame_index": 7}])
        closer.join(timeout=2)
        self.assertTrue(closed.is_set())


if __name__ == "__main__":
    unittest.main()
