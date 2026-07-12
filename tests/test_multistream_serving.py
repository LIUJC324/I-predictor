from __future__ import annotations

import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

import src.serving as serving_api
from src.data.structures import FrameDetections, TrajectoryPrediction
from src.prediction.models import build_motion_predictor
from src.serving import MotionPredictionPipeline, PredictionPipelineConfig


def write_tiny_checkpoint(path: Path) -> None:
    model_config = {
        "architecture": "transformer_fusion",
        "state_dim": 10,
        "quality_dim": 6,
        "error_dim": 4,
        "hidden_dim": 16,
        "future_steps": 2,
        "spatial_channels": 6,
        "transformer_layers": 1,
        "transformer_heads": 4,
        "dropout": 0.0,
    }
    model = build_motion_predictor(model_config)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "model": model_config,
                "data": {
                    "agent_centric": False,
                    "quality_feature_schema": "legacy_v1",
                    "spatial_size": 8,
                },
            },
        },
        path,
    )


class SlowModel:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def __call__(self, **_: object) -> str:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.02)
        with self._lock:
            self.active -= 1
        return "ok"


def make_frame(stream_id: str, frame_index: int = 0) -> FrameDetections:
    return FrameDetections(
        session_id=f"{stream_id}_session",
        frame_index=frame_index,
        frame_timestamp=float(frame_index) * 0.1,
        image_size=[320, 180],
        model_version="unit_test",
        detections=[],
    )


class FakeModelRuntime:
    def __init__(
        self,
        checkpoint_path: Path,
        runtime_instance_id: str = "fake-runtime",
    ) -> None:
        self.checkpoint_path = checkpoint_path.resolve()
        self.runtime_instance_id = runtime_instance_id

    def snapshot(self) -> dict[str, object]:
        return {
            "checkpoint_path": str(self.checkpoint_path),
            "runtime_instance_id": self.runtime_instance_id,
            "model_load_count": 1,
            "inference_calls": 0,
            "inference_failures": 0,
        }


class PipelineConcurrencyProbe:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def enter(self) -> None:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)

    def leave(self) -> None:
        with self.lock:
            self.active -= 1


class FakePipeline:
    def __init__(
        self,
        config: PredictionPipelineConfig,
        *,
        model_runtime: FakeModelRuntime,
        probe: PipelineConcurrencyProbe,
        fail_stream: str = "",
        update_started: threading.Event | None = None,
        release_update: threading.Event | None = None,
    ) -> None:
        self.config = config
        self.model_runtime = model_runtime
        self.probe = probe
        self.fail_stream = fail_stream
        self.update_started = update_started
        self.release_update = release_update
        self.stream_id = str(config.metadata["stream_id"])
        self.frames_processed = 0
        self.failures = 0
        self.reset_count = 0

    def update(self, frame: FrameDetections) -> list[str]:
        self.probe.enter()
        try:
            if self.update_started is not None:
                self.update_started.set()
            if self.release_update is not None and not self.release_update.wait(2.0):
                raise TimeoutError(f"stream {self.stream_id} update was not released")
            time.sleep(0.02)
            if self.stream_id == self.fail_stream:
                self.failures += 1
                raise RuntimeError(f"stream {self.stream_id} failed")
            self.frames_processed += 1
            return [frame.session_id]
        finally:
            self.probe.leave()

    def reset(self) -> None:
        self.reset_count += 1

    def runtime_stats(self) -> dict[str, int | str]:
        return {
            "frames_processed": self.frames_processed,
            "processing_failures": self.failures,
            "manual_resets": self.reset_count,
            "runtime_instance_id": self.model_runtime.runtime_instance_id,
        }


class BlockingFakePipeline(FakePipeline):
    def __init__(
        self,
        config: PredictionPipelineConfig,
        *,
        model_runtime: FakeModelRuntime,
        probe: PipelineConcurrencyProbe,
        entered_events: list[threading.Event],
        release_events: list[threading.Event],
        event_log: list[str],
        **kwargs: object,
    ) -> None:
        super().__init__(
            config,
            model_runtime=model_runtime,
            probe=probe,
            **kwargs,
        )
        self.entered_events = entered_events
        self.release_events = release_events
        self.event_log = event_log
        self.update_calls = 0

    def update(self, frame: FrameDetections) -> list[str]:
        self.probe.enter()
        try:
            self.update_calls += 1
            call_number = self.update_calls
            self.event_log.append(f"update_{call_number}_enter")
            self.entered_events[call_number - 1].set()
            if not self.release_events[call_number - 1].wait(2.0):
                raise TimeoutError(
                    f"stream {self.stream_id} update {call_number} was not released"
                )
            self.frames_processed += 1
            self.event_log.append(f"update_{call_number}_exit")
            return [frame.session_id]
        finally:
            self.probe.leave()

    def reset(self) -> None:
        self.event_log.append("reset")
        super().reset()


class BlockingRuntimeStatsPipeline(FakePipeline):
    def __init__(
        self,
        config: PredictionPipelineConfig,
        *,
        model_runtime: FakeModelRuntime,
        probe: PipelineConcurrencyProbe,
        stats_started: threading.Event,
        release_stats: threading.Event,
        stats_returned: threading.Event,
        mutation_during_collection: threading.Event | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(
            config,
            model_runtime=model_runtime,
            probe=probe,
            **kwargs,
        )
        self.stats_started = stats_started
        self.release_stats = release_stats
        self.stats_returned = stats_returned
        self.mutation_during_collection = mutation_during_collection
        self.block_runtime_stats = False
        self.stats_calls = 0
        self.runtime_stats_error: RuntimeError | None = None

    def update(self, frame: FrameDetections) -> list[str]:
        self._record_mutation_during_collection()
        return super().update(frame)

    def reset(self) -> None:
        self._record_mutation_during_collection()
        super().reset()

    def runtime_stats(self) -> dict[str, int | str]:
        self.stats_calls += 1
        if self.block_runtime_stats:
            self.stats_started.set()
            if not self.release_stats.wait(2.0):
                raise TimeoutError("runtime stats collection was not released")
            if self.runtime_stats_error is not None:
                raise self.runtime_stats_error
            self.stats_returned.set()
        return super().runtime_stats()

    def _record_mutation_during_collection(self) -> None:
        if (
            self.mutation_during_collection is not None
            and self.stats_started.is_set()
            and not self.stats_returned.is_set()
        ):
            self.mutation_during_collection.set()


class SecondCallerFirstLock:
    """Test lock that deterministically lets its second waiter enter first."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._local = threading.local()
        self._attempts = 0
        self.first_waiting = threading.Event()
        self.second_attempted = threading.Event()
        self.second_finished = threading.Event()
        self.release_first = threading.Event()

    def __enter__(self) -> SecondCallerFirstLock:
        with self._guard:
            self._attempts += 1
            attempt = self._attempts
        self._local.attempt = attempt
        if attempt == 1:
            self.first_waiting.set()
            deadline = time.monotonic() + 5.0
            while not self.release_first.wait(0.01):
                if self.second_attempted.is_set():
                    if not self.second_finished.wait(1.0):
                        raise TimeoutError("second lock caller did not finish")
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("first lock caller was not released")
        elif attempt == 2:
            self.second_attempted.set()
        return self

    def __exit__(self, *_: object) -> None:
        if self._local.attempt == 2:
            self.second_finished.set()


class SharedPredictionRuntimeTest(unittest.TestCase):
    def test_prediction_model_runtime_is_public(self) -> None:
        self.assertTrue(hasattr(serving_api, "PredictionModelRuntime"))

    def test_runtime_identity_proves_pipelines_share_the_loaded_instance(self) -> None:
        runtime_type = serving_api.PredictionModelRuntime
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            write_tiny_checkpoint(checkpoint)
            config = PredictionPipelineConfig(
                checkpoint_path=checkpoint,
                device="cpu",
                history_size=2,
            )
            shared = runtime_type(checkpoint_path=checkpoint, device="cpu")
            separate = runtime_type(checkpoint_path=checkpoint, device="cpu")
            first = MotionPredictionPipeline(config, model_runtime=shared)
            second = MotionPredictionPipeline(config, model_runtime=shared)

        shared_snapshot = shared.snapshot()
        self.assertEqual(shared_snapshot["model_load_count"], 1)
        self.assertIn("runtime_instance_id", shared_snapshot)
        self.assertTrue(shared_snapshot["runtime_instance_id"])
        self.assertNotEqual(
            shared_snapshot["runtime_instance_id"],
            separate.snapshot()["runtime_instance_id"],
        )
        self.assertEqual(
            first.runtime_stats()["runtime_instance_id"],
            shared_snapshot["runtime_instance_id"],
        )
        self.assertEqual(
            second.runtime_stats()["runtime_instance_id"],
            shared_snapshot["runtime_instance_id"],
        )

    def test_two_pipelines_share_one_loaded_model_runtime(self) -> None:
        runtime_type = getattr(serving_api, "PredictionModelRuntime", None)
        self.assertIsNotNone(runtime_type)
        if runtime_type is None:
            return
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            write_tiny_checkpoint(checkpoint)
            config = PredictionPipelineConfig(
                checkpoint_path=checkpoint,
                device="cpu",
                history_size=2,
            )
            runtime = runtime_type(checkpoint_path=checkpoint, device="cpu")

            first = MotionPredictionPipeline(config, model_runtime=runtime)
            second = MotionPredictionPipeline(config, model_runtime=runtime)

        self.assertIs(first.model_runtime, runtime)
        self.assertIs(second.model_runtime, runtime)
        self.assertIs(first.model, second.model)
        self.assertEqual(runtime.snapshot()["model_load_count"], 1)

    def test_shared_runtime_rejects_pipeline_checkpoint_mismatch(self) -> None:
        runtime_type = getattr(serving_api, "PredictionModelRuntime", None)
        self.assertIsNotNone(runtime_type)
        if runtime_type is None:
            return
        with tempfile.TemporaryDirectory() as tmp:
            first_checkpoint = Path(tmp) / "first.pt"
            second_checkpoint = Path(tmp) / "second.pt"
            write_tiny_checkpoint(first_checkpoint)
            write_tiny_checkpoint(second_checkpoint)
            runtime = runtime_type(checkpoint_path=first_checkpoint, device="cpu")

            with self.assertRaisesRegex(ValueError, "checkpoint"):
                MotionPredictionPipeline(
                    PredictionPipelineConfig(
                        checkpoint_path=second_checkpoint,
                        device="cpu",
                    ),
                    model_runtime=runtime,
                )

    def test_shared_runtime_serializes_concurrent_model_forward(self) -> None:
        runtime_type = getattr(serving_api, "PredictionModelRuntime", None)
        self.assertIsNotNone(runtime_type)
        if runtime_type is None:
            return
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            write_tiny_checkpoint(checkpoint)
            runtime = runtime_type(checkpoint_path=checkpoint, device="cpu")
            slow_model = SlowModel()
            runtime.model = slow_model

            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(
                        runtime.forward,
                        history_states=None,
                        spatial_tensor=None,
                        quality_features=None,
                        recent_error=None,
                    )
                    for _ in range(2)
                ]
                self.assertEqual([future.result() for future in futures], ["ok", "ok"])

        self.assertEqual(slow_model.max_active, 1)
        self.assertEqual(runtime.snapshot()["inference_calls"], 2)


class MultiStreamPredictionServiceTest(unittest.TestCase):
    def test_multistream_service_is_public(self) -> None:
        for name in (
            "MultiStreamPredictionService",
            "MultiStreamServiceConfig",
            "StreamCapacityError",
        ):
            self.assertTrue(hasattr(serving_api, name), name)

    def _build_fake_service(
        self,
        root: Path,
        *,
        max_streams: int = 4,
        idle_timeout_seconds: float = 0.0,
        clock=lambda: 0.0,
        fail_stream: str = "",
        pipeline_registry: list[FakePipeline] | None = None,
        pipeline_type: type[FakePipeline] = FakePipeline,
        pipeline_kwargs: dict[str, object] | None = None,
        update_started: threading.Event | None = None,
        release_update: threading.Event | None = None,
    ):
        service_type = getattr(serving_api, "MultiStreamPredictionService", None)
        config_type = getattr(serving_api, "MultiStreamServiceConfig", None)
        self.assertIsNotNone(service_type)
        self.assertIsNotNone(config_type)
        if service_type is None or config_type is None:
            return None, None
        checkpoint = root / "fake.pt"
        probe = PipelineConcurrencyProbe()
        runtime = FakeModelRuntime(checkpoint)

        def factory(config, *, model_runtime):
            kwargs = dict(pipeline_kwargs or {})
            kwargs.update(
                update_started=update_started,
                release_update=release_update,
            )
            pipeline = pipeline_type(
                config,
                model_runtime=model_runtime,
                probe=probe,
                fail_stream=fail_stream,
                **kwargs,
            )
            if pipeline_registry is not None:
                pipeline_registry.append(pipeline)
            return pipeline

        service = service_type(
            config_type(
                pipeline_config=PredictionPipelineConfig(
                    checkpoint_path=checkpoint,
                    device="cpu",
                ),
                max_streams=max_streams,
                idle_timeout_seconds=idle_timeout_seconds,
            ),
            model_runtime=runtime,
            pipeline_factory=factory,
            clock=clock,
        )
        return service, probe

    def _assert_fake_runtime_identity_is_consistent(
        self,
        snapshot: dict[str, object],
    ) -> None:
        self.assertEqual(
            snapshot.get("service_runtime_instance_id"),
            "fake-runtime",
        )
        self.assertEqual(
            snapshot.get("per_stream_runtime_instance_ids"),
            {"camera_a": "fake-runtime"},
        )
        self.assertEqual(snapshot.get("missing_runtime_instance_id_streams"), [])
        self.assertEqual(
            snapshot.get("mismatched_runtime_instance_id_streams"),
            [],
        )
        self.assertFalse(snapshot.get("service_runtime_identity_missing"))
        self.assertIs(snapshot.get("runtime_identity_consistent"), True)
        self.assertEqual(snapshot["runtime_instance_ids"], ["fake-runtime"])

    def test_live_stats_are_labeled_and_expose_per_stream_runtime_identity(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(Path(tmp))
            self.assertIsNotNone(service)
            if service is None:
                return

            service.update("camera_a", make_frame("camera_a"))
            stats = service.runtime_stats()

        self.assertIn("snapshot_mode", stats)
        self.assertEqual(stats["snapshot_mode"], "live")
        self.assertLessEqual(
            stats["snapshot_started_at"],
            stats["snapshot_finished_at"],
        )
        self.assertEqual(stats["runtime_instance_ids"], ["fake-runtime"])
        self.assertEqual(
            stats["per_stream"]["camera_a"]["runtime_instance_id"],
            "fake-runtime",
        )
        self._assert_fake_runtime_identity_is_consistent(stats)

    def test_snapshot_reports_streams_missing_runtime_identity(self) -> None:
        class MissingRuntimeIdentityPipeline(FakePipeline):
            def runtime_stats(self) -> dict[str, int | str]:
                stats = super().runtime_stats()
                stats.pop("runtime_instance_id")
                return stats

        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_type=MissingRuntimeIdentityPipeline,
            )
            self.assertIsNotNone(service)
            if service is None:
                return

            service.update("camera_a", make_frame("camera_a"))
            stats = service.runtime_stats()

        self.assertEqual(stats.get("service_runtime_instance_id"), "fake-runtime")
        self.assertEqual(
            stats.get("per_stream_runtime_instance_ids"),
            {"camera_a": ""},
        )
        self.assertEqual(
            stats.get("missing_runtime_instance_id_streams"),
            ["camera_a"],
        )
        self.assertEqual(
            stats.get("mismatched_runtime_instance_id_streams"),
            [],
        )
        self.assertIs(stats.get("runtime_identity_consistent"), False)
        self.assertEqual(stats["runtime_instance_ids"], ["fake-runtime"])

    def test_snapshot_reports_streams_with_mismatched_runtime_identity(self) -> None:
        class MismatchedRuntimeIdentityPipeline(FakePipeline):
            def runtime_stats(self) -> dict[str, int | str]:
                return {
                    **super().runtime_stats(),
                    "runtime_instance_id": "wrong-runtime",
                }

        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_type=MismatchedRuntimeIdentityPipeline,
            )
            self.assertIsNotNone(service)
            if service is None:
                return

            service.update("camera_a", make_frame("camera_a"))
            stats = service.runtime_stats()

        self.assertEqual(stats.get("service_runtime_instance_id"), "fake-runtime")
        self.assertEqual(
            stats.get("per_stream_runtime_instance_ids"),
            {"camera_a": "wrong-runtime"},
        )
        self.assertEqual(stats.get("missing_runtime_instance_id_streams"), [])
        self.assertEqual(
            stats.get("mismatched_runtime_instance_id_streams"),
            ["camera_a"],
        )
        self.assertIs(stats.get("runtime_identity_consistent"), False)
        self.assertEqual(
            stats["runtime_instance_ids"],
            ["fake-runtime", "wrong-runtime"],
        )

    def test_snapshot_reports_missing_service_runtime_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(Path(tmp))
            self.assertIsNotNone(service)
            if service is None:
                return
            service.update("camera_a", make_frame("camera_a"))
            original_runtime_snapshot = service.model_runtime.snapshot

            def snapshot_without_runtime_identity() -> dict[str, object]:
                runtime_snapshot = original_runtime_snapshot()
                runtime_snapshot.pop("runtime_instance_id")
                return runtime_snapshot

            service.model_runtime.snapshot = snapshot_without_runtime_identity
            stats = service.runtime_stats()

        self.assertEqual(stats.get("service_runtime_instance_id"), "")
        self.assertIs(stats.get("service_runtime_identity_missing"), True)
        self.assertEqual(
            stats.get("per_stream_runtime_instance_ids"),
            {"camera_a": "fake-runtime"},
        )
        self.assertEqual(stats.get("missing_runtime_instance_id_streams"), [])
        self.assertEqual(
            stats.get("mismatched_runtime_instance_id_streams"),
            [],
        )
        self.assertIs(stats.get("runtime_identity_consistent"), False)
        self.assertEqual(stats["runtime_instance_ids"], ["fake-runtime"])

    def test_quiescent_snapshot_waits_for_admitted_update_and_reports_zero_active(
        self,
    ) -> None:
        update_started = threading.Event()
        release_update = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                update_started=update_started,
                release_update=release_update,
            )
            self.assertIsNotNone(service)
            if service is None:
                return

            with ThreadPoolExecutor(max_workers=2) as executor:
                update_future = executor.submit(
                    service.update,
                    "camera_a",
                    make_frame("camera_a"),
                )
                try:
                    self.assertTrue(update_started.wait(1.0))
                    snapshot_method = getattr(service, "snapshot_quiescent", None)
                    self.assertIsNotNone(snapshot_method)
                    if snapshot_method is None:
                        return
                    snapshot_future = executor.submit(snapshot_method)
                    with service._condition:
                        self.assertTrue(
                            service._condition.wait_for(
                                lambda: service._quiescing,
                                timeout=1.0,
                            )
                        )
                    self.assertFalse(snapshot_future.done())

                    release_update.set()
                    self.assertEqual(
                        update_future.result(timeout=2.0),
                        ["camera_a_session"],
                    )
                    snapshot = snapshot_future.result(timeout=2.0)
                finally:
                    release_update.set()

        self.assertEqual(snapshot["snapshot_mode"], "quiescent")
        self.assertEqual(snapshot["active_operations"], 0)
        self.assertLessEqual(
            snapshot["snapshot_started_at"],
            snapshot["snapshot_finished_at"],
        )
        self.assertEqual(snapshot["runtime_instance_ids"], ["fake-runtime"])
        self.assertEqual(
            snapshot["per_stream"]["camera_a"]["runtime_instance_id"],
            "fake-runtime",
        )
        self.assertEqual(
            snapshot["per_stream"]["camera_a"]["service_successful_updates"],
            1,
        )
        self._assert_fake_runtime_identity_is_consistent(snapshot)

    def test_quiescent_snapshot_releases_barrier_when_drain_wait_raises(
        self,
    ) -> None:
        update_started = threading.Event()
        release_update = threading.Event()
        wait_failure_injected = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                update_started=update_started,
                release_update=release_update,
            )
            self.assertIsNotNone(service)
            if service is None:
                return
            snapshot_method = getattr(service, "snapshot_quiescent", None)
            self.assertIsNotNone(snapshot_method)
            if snapshot_method is None:
                return

            with ThreadPoolExecutor(max_workers=1) as executor:
                update_future = executor.submit(
                    service.update,
                    "camera_a",
                    make_frame("camera_a"),
                )
                self.assertTrue(update_started.wait(1.0))
                original_condition_wait = service._condition.wait

                def failing_condition_wait(timeout: float | None = None) -> bool:
                    if (
                        service._quiescing
                        and service._active_operations > 0
                        and not wait_failure_injected.is_set()
                    ):
                        wait_failure_injected.set()
                        raise RuntimeError("injected drain wait failure")
                    return original_condition_wait(timeout)

                service._condition.wait = failing_condition_wait
                try:
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "injected drain wait failure",
                    ):
                        snapshot_method()
                    self.assertTrue(wait_failure_injected.is_set())
                    with service._condition:
                        self.assertFalse(service._quiescing)
                finally:
                    service._condition.wait = original_condition_wait
                    release_update.set()
                self.assertEqual(
                    update_future.result(timeout=2.0),
                    ["camera_a_session"],
                )

    def test_quiescent_snapshot_releases_barrier_when_collection_raises(
        self,
    ) -> None:
        stats_started = threading.Event()
        release_stats = threading.Event()
        stats_returned = threading.Event()
        pipelines: list[FakePipeline] = []

        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=BlockingRuntimeStatsPipeline,
                pipeline_kwargs={
                    "stats_started": stats_started,
                    "release_stats": release_stats,
                    "stats_returned": stats_returned,
                },
            )
            self.assertIsNotNone(service)
            if service is None:
                return
            service.update("camera_a", make_frame("camera_a", 0))
            pipeline = pipelines[0]
            self.assertIsInstance(pipeline, BlockingRuntimeStatsPipeline)
            pipeline.block_runtime_stats = True
            pipeline.runtime_stats_error = RuntimeError(
                "injected snapshot collection failure"
            )

            with ThreadPoolExecutor(max_workers=1) as executor:
                snapshot_future = executor.submit(service.snapshot_quiescent)
                try:
                    self.assertTrue(stats_started.wait(1.0))
                    with service._condition:
                        self.assertTrue(service._quiescing)
                        self.assertEqual(service._active_operations, 0)

                    release_stats.set()
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "injected snapshot collection failure",
                    ):
                        snapshot_future.result(timeout=2.0)
                finally:
                    release_stats.set()

            with service._condition:
                self.assertFalse(service._quiescing)
                self.assertEqual(service._active_operations, 0)

            pipeline.runtime_stats_error = None
            pipeline.block_runtime_stats = False
            self.assertEqual(
                service.update("camera_a", make_frame("camera_a", 1)),
                ["camera_a_session"],
            )
            self.assertTrue(service.reset_stream("camera_a"))
            with service._condition:
                self.assertFalse(service._quiescing)
                self.assertEqual(service._active_operations, 0)

    def test_quiescent_snapshot_blocks_new_admission_until_collection_finishes(
        self,
    ) -> None:
        stats_started = threading.Event()
        release_stats = threading.Event()
        stats_returned = threading.Event()
        mutation_during_collection = threading.Event()
        admission_attempted = [threading.Event(), threading.Event()]
        admission_guard = threading.Lock()
        admission_count = 0
        pipelines: list[FakePipeline] = []

        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=BlockingRuntimeStatsPipeline,
                pipeline_kwargs={
                    "stats_started": stats_started,
                    "release_stats": release_stats,
                    "stats_returned": stats_returned,
                    "mutation_during_collection": mutation_during_collection,
                },
            )
            self.assertIsNotNone(service)
            if service is None:
                return
            service.update("camera_a", make_frame("camera_a", 0))
            pipeline = pipelines[0]
            self.assertIsInstance(pipeline, BlockingRuntimeStatsPipeline)
            pipeline.block_runtime_stats = True

            snapshot_method = getattr(service, "snapshot_quiescent", None)
            self.assertIsNotNone(snapshot_method)
            if snapshot_method is None:
                return
            original_begin_operation = service._begin_operation_locked

            def observed_begin_operation() -> None:
                nonlocal admission_count
                with admission_guard:
                    attempt = admission_count
                    admission_count += 1
                admission_attempted[attempt].set()
                original_begin_operation()

            service._begin_operation_locked = observed_begin_operation

            with ThreadPoolExecutor(max_workers=3) as executor:
                snapshot_future = executor.submit(snapshot_method)
                try:
                    self.assertTrue(stats_started.wait(1.0))
                    update_future = executor.submit(
                        service.update,
                        "camera_a",
                        make_frame("camera_a", 1),
                    )
                    reset_future = executor.submit(service.reset_stream, "camera_a")
                    for attempted in admission_attempted:
                        self.assertTrue(attempted.wait(1.0))

                    with service._condition:
                        self.assertEqual(service._active_operations, 0)
                    self.assertFalse(update_future.done())
                    self.assertFalse(reset_future.done())
                    self.assertFalse(stats_returned.is_set())
                    self.assertFalse(mutation_during_collection.is_set())

                    release_stats.set()
                    snapshot = snapshot_future.result(timeout=2.0)
                    self.assertEqual(
                        update_future.result(timeout=2.0),
                        ["camera_a_session"],
                    )
                    self.assertTrue(reset_future.result(timeout=2.0))
                finally:
                    release_stats.set()

        self.assertEqual(snapshot["snapshot_mode"], "quiescent")
        self.assertEqual(snapshot["active_operations"], 0)
        self.assertEqual(
            snapshot["per_stream"]["camera_a"]["service_successful_updates"],
            1,
        )
        self.assertTrue(stats_returned.is_set())
        self.assertFalse(mutation_during_collection.is_set())

    def test_close_and_quiescent_snapshot_do_not_deadlock(self) -> None:
        stats_started = threading.Event()
        release_stats = threading.Event()
        stats_returned = threading.Event()
        admission_attempted = threading.Event()
        pipelines: list[FakePipeline] = []

        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=BlockingRuntimeStatsPipeline,
                pipeline_kwargs={
                    "stats_started": stats_started,
                    "release_stats": release_stats,
                    "stats_returned": stats_returned,
                },
            )
            self.assertIsNotNone(service)
            if service is None:
                return
            service.update("camera_a", make_frame("camera_a", 0))
            pipeline = pipelines[0]
            self.assertIsInstance(pipeline, BlockingRuntimeStatsPipeline)
            pipeline.block_runtime_stats = True

            snapshot_method = getattr(service, "snapshot_quiescent", None)
            self.assertIsNotNone(snapshot_method)
            if snapshot_method is None:
                return
            original_begin_operation = service._begin_operation_locked

            def observed_begin_operation() -> None:
                admission_attempted.set()
                original_begin_operation()

            service._begin_operation_locked = observed_begin_operation

            with ThreadPoolExecutor(max_workers=3) as executor:
                snapshot_future = executor.submit(snapshot_method)
                try:
                    self.assertTrue(stats_started.wait(1.0))
                    waiting_update = executor.submit(
                        service.update,
                        "camera_b",
                        make_frame("camera_b", 0),
                    )
                    self.assertTrue(admission_attempted.wait(1.0))
                    close_future = executor.submit(service.close)
                    with service._condition:
                        self.assertTrue(
                            service._condition.wait_for(
                                lambda: service._state == "closing",
                                timeout=1.0,
                            )
                        )

                    with self.assertRaises(serving_api.MultiStreamServiceClosedError):
                        waiting_update.result(timeout=1.0)
                    with self.assertRaises(serving_api.MultiStreamServiceClosedError):
                        snapshot_method()
                    self.assertFalse(snapshot_future.done())
                    self.assertFalse(close_future.done())
                    self.assertEqual(pipeline.reset_count, 0)

                    release_stats.set()
                    snapshot = snapshot_future.result(timeout=2.0)
                    self.assertIsNone(close_future.result(timeout=2.0))
                finally:
                    release_stats.set()

            self.assertEqual(snapshot["snapshot_mode"], "quiescent")
            self.assertEqual(snapshot["active_operations"], 0)
            self.assertEqual(pipeline.reset_count, 1)
            self.assertEqual(service.runtime_stats()["service_state"], "closed")
            with self.assertRaises(serving_api.MultiStreamServiceClosedError):
                snapshot_method()

    def test_concurrent_quiescent_snapshots_are_serialized_and_release_barrier(
        self,
    ) -> None:
        stats_started = threading.Event()
        release_stats = threading.Event()
        stats_returned = threading.Event()
        second_snapshot_called = threading.Event()
        second_snapshot_waiting = threading.Event()
        pipelines: list[FakePipeline] = []

        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=BlockingRuntimeStatsPipeline,
                pipeline_kwargs={
                    "stats_started": stats_started,
                    "release_stats": release_stats,
                    "stats_returned": stats_returned,
                },
            )
            self.assertIsNotNone(service)
            if service is None:
                return
            service.update("camera_a", make_frame("camera_a", 0))
            pipeline = pipelines[0]
            self.assertIsInstance(pipeline, BlockingRuntimeStatsPipeline)
            pipeline.block_runtime_stats = True

            snapshot_method = getattr(service, "snapshot_quiescent", None)
            self.assertIsNotNone(snapshot_method)
            if snapshot_method is None:
                return

            with ThreadPoolExecutor(max_workers=2) as executor:
                first_snapshot = executor.submit(snapshot_method)
                try:
                    self.assertTrue(stats_started.wait(1.0))
                    original_condition_wait = service._condition.wait

                    def observed_condition_wait(timeout=None):
                        if service._quiescing:
                            second_snapshot_waiting.set()
                        return original_condition_wait(timeout)

                    service._condition.wait = observed_condition_wait

                    def take_second_snapshot():
                        second_snapshot_called.set()
                        return snapshot_method()

                    second_snapshot = executor.submit(take_second_snapshot)
                    self.assertTrue(second_snapshot_called.wait(1.0))
                    self.assertTrue(second_snapshot_waiting.wait(1.0))
                    self.assertEqual(pipeline.stats_calls, 1)

                    release_stats.set()
                    first = first_snapshot.result(timeout=2.0)
                    second = second_snapshot.result(timeout=2.0)
                finally:
                    release_stats.set()

            with service._condition:
                self.assertFalse(service._quiescing)

        self.assertEqual(first["snapshot_mode"], "quiescent")
        self.assertEqual(second["snapshot_mode"], "quiescent")
        self.assertEqual(pipeline.stats_calls, 2)

    def test_close_waits_for_two_admitted_same_stream_updates_and_no_update_runs_after_return(
        self,
    ) -> None:
        entered_events = [threading.Event(), threading.Event()]
        release_events = [threading.Event(), threading.Event()]
        event_log: list[str] = []
        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=BlockingFakePipeline,
                pipeline_kwargs={
                    "entered_events": entered_events,
                    "release_events": release_events,
                    "event_log": event_log,
                },
            )
            self.assertIsNotNone(service)
            if service is None:
                return

            with ThreadPoolExecutor(max_workers=3) as executor:
                first_update = executor.submit(
                    service.update,
                    "camera_a",
                    make_frame("camera_a", 0),
                )
                try:
                    self.assertTrue(entered_events[0].wait(1.0))
                    second_update = executor.submit(
                        service.update,
                        "camera_a",
                        make_frame("camera_a", 1),
                    )
                    with service._condition:
                        self.assertTrue(
                            service._condition.wait_for(
                                lambda: service._active_operations == 2,
                                timeout=1.0,
                            )
                        )
                    close_future = executor.submit(service.close)
                    with service._condition:
                        self.assertTrue(
                            service._condition.wait_for(
                                lambda: service._state == "closing",
                                timeout=1.0,
                            )
                        )
                    self.assertFalse(close_future.done())

                    release_events[0].set()
                    self.assertTrue(entered_events[1].wait(1.0))
                    self.assertFalse(close_future.done())

                    release_events[1].set()
                    self.assertEqual(first_update.result(timeout=2.0), ["camera_a_session"])
                    self.assertEqual(second_update.result(timeout=2.0), ["camera_a_session"])
                    self.assertIsNone(close_future.result(timeout=2.0))
                finally:
                    for event in release_events:
                        event.set()

            pipeline = pipelines[0]
            stats = service.runtime_stats()
            self.assertEqual(pipeline.frames_processed, 2)
            self.assertEqual(pipeline.reset_count, 1)
            self.assertLess(event_log.index("update_1_exit"), event_log.index("reset"))
            self.assertLess(event_log.index("update_2_exit"), event_log.index("reset"))
            self.assertEqual(stats["service_state"], "closed")
            self.assertEqual(stats["active_operations"], 0)
            self.assertTrue(stats["closed"])

            update_calls = pipeline.update_calls
            with self.assertRaises(serving_api.MultiStreamServiceClosedError):
                service.update("camera_a", make_frame("camera_a", 2))
            self.assertEqual(pipeline.update_calls, update_calls)

    def test_closing_rejects_new_updates_and_concurrent_close_resets_once(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                update_started=entered,
                release_update=release,
            )
            self.assertIsNotNone(service)
            if service is None:
                return

            with ThreadPoolExecutor(max_workers=3) as executor:
                update_future = executor.submit(
                    service.update,
                    "camera_a",
                    make_frame("camera_a"),
                )
                try:
                    self.assertTrue(entered.wait(1.0))
                    first_close = executor.submit(service.close)
                    with service._condition:
                        self.assertTrue(
                            service._condition.wait_for(
                                lambda: service._state == "closing",
                                timeout=1.0,
                            )
                        )
                    second_close = executor.submit(service.close)
                    with service._condition:
                        self.assertTrue(
                            service._condition.wait_for(
                                lambda: service._close_wait_count == 2,
                                timeout=1.0,
                            )
                        )

                    closed_error = serving_api.MultiStreamServiceClosedError
                    mutators = (
                        lambda: service.update("camera_b", make_frame("camera_b")),
                        lambda: service.reset_stream("camera_a"),
                        lambda: service.remove_stream("camera_a"),
                        service.evict_idle,
                    )
                    for mutate in mutators:
                        with self.assertRaises(closed_error):
                            mutate()
                    self.assertFalse(first_close.done())
                    self.assertFalse(second_close.done())

                    release.set()
                    self.assertEqual(update_future.result(timeout=2.0), ["camera_a_session"])
                    self.assertIsNone(first_close.result(timeout=2.0))
                    self.assertIsNone(second_close.result(timeout=2.0))
                finally:
                    release.set()

            stats = service.runtime_stats()
            self.assertEqual(pipelines[0].reset_count, 1)
            self.assertEqual(stats["service_state"], "closed")
            self.assertEqual(stats["close_wait_count"], 2)

    def test_failed_first_frame_resets_pipeline_and_releases_capacity(self) -> None:
        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                max_streams=1,
                fail_stream="bad",
                pipeline_registry=pipelines,
            )
            self.assertIsNotNone(service)
            if service is None:
                return

            with self.assertRaisesRegex(RuntimeError, "bad"):
                service.update("bad", make_frame("bad"))
            self.assertEqual(pipelines[0].reset_count, 1)

            self.assertEqual(
                service.update("good", make_frame("good")),
                ["good_session"],
            )
            stats = service.runtime_stats()

        self.assertEqual(stats["stream_ids"], ["good"])
        self.assertEqual(pipelines[0].reset_count, 1)
        self.assertEqual(pipelines[1].frames_processed, 1)

    def test_idle_eviction_and_remove_reset_the_pipeline_once(self) -> None:
        clock_value = [0.0]
        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                idle_timeout_seconds=5.0,
                clock=lambda: clock_value[0],
                pipeline_registry=pipelines,
            )
            self.assertIsNotNone(service)
            if service is None:
                return

            service.update("idle", make_frame("idle"))
            idle_pipeline = pipelines[0]
            clock_value[0] = 5.0
            self.assertEqual(service.evict_idle(), ["idle"])
            self.assertEqual(idle_pipeline.reset_count, 1)
            self.assertEqual(service.evict_idle(), [])
            self.assertEqual(idle_pipeline.reset_count, 1)

            service.update("removed", make_frame("removed"))
            removed_pipeline = pipelines[1]
            self.assertTrue(service.remove_stream("removed"))
            self.assertEqual(removed_pipeline.reset_count, 1)
            self.assertFalse(service.remove_stream("removed"))
            self.assertEqual(removed_pipeline.reset_count, 1)

    def test_close_attempts_every_reset_and_finishes_closed_when_one_reset_fails(
        self,
    ) -> None:
        reset_entered = threading.Event()
        release_reset = threading.Event()
        reset_attempts: list[str] = []

        class ResetFailingPipeline(FakePipeline):
            def reset(self) -> None:
                super().reset()
                reset_attempts.append(self.stream_id)
                if self.stream_id == "bad_reset":
                    reset_entered.set()
                    if not release_reset.wait(2.0):
                        raise TimeoutError("reset was not released")
                    raise ValueError("bad reset")

        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=ResetFailingPipeline,
            )
            self.assertIsNotNone(service)
            if service is None:
                return
            service.update("bad_reset", make_frame("bad_reset"))
            service.update("good_reset", make_frame("good_reset"))

            with ThreadPoolExecutor(max_workers=2) as executor:
                first_close = executor.submit(service.close)
                try:
                    self.assertTrue(reset_entered.wait(1.0))
                    second_close = executor.submit(service.close)
                    self.assertFalse(second_close.done())
                    release_reset.set()

                    with self.assertRaisesRegex(RuntimeError, "pipeline reset") as caught:
                        first_close.result(timeout=2.0)
                    self.assertIsInstance(caught.exception.__cause__, ValueError)
                    self.assertIsNone(second_close.result(timeout=2.0))
                finally:
                    release_reset.set()

            stats = service.runtime_stats()

        self.assertCountEqual(reset_attempts, ["bad_reset", "good_reset"])
        self.assertEqual([pipeline.reset_count for pipeline in pipelines], [1, 1])
        self.assertEqual(stats["service_state"], "closed")
        self.assertTrue(stats["closed"])
        self.assertEqual(stats["active_streams"], 0)

    def test_same_stream_is_serialized_while_different_streams_can_overlap(self) -> None:
        overlap_barrier = threading.Barrier(2)

        class OverlapPipeline(FakePipeline):
            def update(self, frame: FrameDetections) -> list[str]:
                self.probe.enter()
                try:
                    overlap_barrier.wait(timeout=2.0)
                    self.frames_processed += 1
                    return [frame.session_id]
                finally:
                    self.probe.leave()

        with tempfile.TemporaryDirectory() as tmp:
            service, probe = self._build_fake_service(Path(tmp))
            self.assertIsNotNone(service)
            if service is None:
                return
            with ThreadPoolExecutor(max_workers=2) as executor:
                same_stream = [
                    executor.submit(service.update, "camera_a", make_frame("camera_a", index))
                    for index in range(2)
                ]
                [future.result() for future in same_stream]
            self.assertEqual(probe.max_active, 1)

            overlap_service, overlap_probe = self._build_fake_service(
                Path(tmp),
                pipeline_type=OverlapPipeline,
            )
            self.assertIsNotNone(overlap_service)
            if overlap_service is None:
                return
            with ThreadPoolExecutor(max_workers=2) as executor:
                different_streams = [
                    executor.submit(
                        overlap_service.update,
                        stream_id,
                        make_frame(stream_id, 0),
                    )
                    for stream_id in ("camera_b", "camera_c")
                ]
                [future.result() for future in different_streams]

        self.assertEqual(overlap_probe.max_active, 2)

    def test_same_stream_updates_follow_service_admission_order(self) -> None:
        observed_frames: list[int] = []

        class RecordingPipeline(FakePipeline):
            def update(self, frame: FrameDetections) -> list[str]:
                observed_frames.append(frame.frame_index)
                return super().update(frame)

        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=RecordingPipeline,
            )
            self.assertIsNotNone(service)
            if service is None:
                return
            service.update("camera_a", make_frame("camera_a", 0))
            observed_frames.clear()

            unfair_lock = SecondCallerFirstLock()
            with service._condition:
                service._slots["camera_a"].lock = unfair_lock

            with ThreadPoolExecutor(max_workers=2) as executor:
                first = executor.submit(
                    service.update,
                    "camera_a",
                    make_frame("camera_a", 1),
                )
                self.assertTrue(unfair_lock.first_waiting.wait(1.0))
                second = executor.submit(
                    service.update,
                    "camera_a",
                    make_frame("camera_a", 2),
                )
                with service._condition:
                    self.assertTrue(
                        service._condition.wait_for(
                            lambda: service._active_operations == 2,
                            timeout=2.0,
                        )
                    )
                try:
                    self.assertFalse(unfair_lock.second_attempted.wait(0.1))
                finally:
                    unfair_lock.release_first.set()
                self.assertEqual(first.result(timeout=3.0), ["camera_a_session"])
                self.assertEqual(second.result(timeout=3.0), ["camera_a_session"])

        self.assertEqual(observed_frames, [1, 2])

    def test_reset_stream_and_update_share_service_admission_order(self) -> None:
        event_log: list[str] = []

        class RecordingPipeline(FakePipeline):
            def update(self, frame: FrameDetections) -> list[str]:
                event_log.append(f"update_{frame.frame_index}")
                return super().update(frame)

            def reset(self) -> None:
                event_log.append("reset")
                super().reset()

        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_type=RecordingPipeline,
            )
            self.assertIsNotNone(service)
            if service is None:
                return
            service.update("camera_a", make_frame("camera_a", 0))
            event_log.clear()

            unfair_lock = SecondCallerFirstLock()
            with service._condition:
                service._slots["camera_a"].lock = unfair_lock

            with ThreadPoolExecutor(max_workers=2) as executor:
                reset = executor.submit(service.reset_stream, "camera_a")
                self.assertTrue(unfair_lock.first_waiting.wait(1.0))
                update = executor.submit(
                    service.update,
                    "camera_a",
                    make_frame("camera_a", 1),
                )
                with service._condition:
                    self.assertTrue(
                        service._condition.wait_for(
                            lambda: service._active_operations == 2,
                            timeout=2.0,
                        )
                    )
                try:
                    self.assertFalse(unfair_lock.second_attempted.wait(0.1))
                finally:
                    unfair_lock.release_first.set()
                self.assertTrue(reset.result(timeout=3.0))
                self.assertEqual(update.result(timeout=3.0), ["camera_a_session"])

        self.assertEqual(event_log, ["reset", "update_1"])

    def test_unexpected_failure_resets_before_next_admitted_same_stream_update(
        self,
    ) -> None:
        first_started = threading.Event()
        release_first = threading.Event()
        event_log: list[str] = []

        class DirtyFailingPipeline(FakePipeline):
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)
                self.dirty = False

            def update(self, frame: FrameDetections) -> list[str]:
                if frame.frame_index == 0:
                    self.dirty = True
                    event_log.append("dirty")
                    first_started.set()
                    if not release_first.wait(2.0):
                        raise TimeoutError("dirty update was not released")
                    raise RuntimeError("unexpected dirty failure")
                if self.dirty:
                    raise RuntimeError("dirty pipeline was reused")
                event_log.append("clean")
                self.frames_processed += 1
                return [frame.session_id]

            def reset(self) -> None:
                event_log.append("reset")
                self.dirty = False
                super().reset()

        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=DirtyFailingPipeline,
            )
            self.assertIsNotNone(service)
            if service is None:
                return

            with ThreadPoolExecutor(max_workers=2) as executor:
                first = executor.submit(
                    service.update,
                    "camera_a",
                    make_frame("camera_a", 0),
                )
                try:
                    self.assertTrue(first_started.wait(1.0))
                    second = executor.submit(
                        service.update,
                        "camera_a",
                        make_frame("camera_a", 1),
                    )
                    with service._condition:
                        self.assertTrue(
                            service._condition.wait_for(
                                lambda: service._active_operations == 2,
                                timeout=1.0,
                            )
                        )
                    release_first.set()
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "unexpected dirty failure",
                    ):
                        first.result(timeout=2.0)
                    self.assertEqual(
                        second.result(timeout=2.0),
                        ["camera_a_session"],
                    )
                finally:
                    release_first.set()

        self.assertEqual(event_log, ["dirty", "reset", "clean"])
        self.assertEqual(pipelines[0].reset_count, 1)

    def test_reset_failure_quarantines_pipeline_and_preserves_update_error(
        self,
    ) -> None:
        first_started = threading.Event()
        release_first = threading.Event()

        class ResetFailingPipeline(FakePipeline):
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)
                self.dirty = False
                self.update_frames: list[int] = []

            def update(self, frame: FrameDetections) -> list[str]:
                self.update_frames.append(frame.frame_index)
                if frame.frame_index == 0:
                    self.dirty = True
                    first_started.set()
                    if not release_first.wait(2.0):
                        raise TimeoutError("dirty update was not released")
                    raise RuntimeError("primary update failure")
                if self.dirty:
                    raise RuntimeError("quarantined pipeline was reused")
                self.frames_processed += 1
                return [frame.session_id]

            def reset(self) -> None:
                self.reset_count += 1
                raise ValueError("reset cleanup failed")

        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=ResetFailingPipeline,
            )
            self.assertIsNotNone(service)
            if service is None:
                return

            with ThreadPoolExecutor(max_workers=3) as executor:
                first = executor.submit(
                    service.update,
                    "camera_a",
                    make_frame("camera_a", 0),
                )
                try:
                    self.assertTrue(first_started.wait(1.0))
                    second = executor.submit(
                        service.update,
                        "camera_a",
                        make_frame("camera_a", 1),
                    )
                    with service._condition:
                        self.assertTrue(
                            service._condition.wait_for(
                                lambda: service._active_operations == 2,
                                timeout=1.0,
                            )
                        )
                    queued_reset = executor.submit(service.reset_stream, "camera_a")
                    with service._condition:
                        self.assertTrue(
                            service._condition.wait_for(
                                lambda: service._active_operations == 3,
                                timeout=1.0,
                            )
                        )
                    release_first.set()
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "primary update failure",
                    ) as first_error:
                        first.result(timeout=2.0)
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "pipeline is quarantined",
                    ) as second_error:
                        second.result(timeout=2.0)
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "pipeline is quarantined",
                    ) as reset_error:
                        queued_reset.result(timeout=2.0)
                finally:
                    release_first.set()

            self.assertTrue(
                any(
                    "pipeline reset failed after update error" in note
                    for note in getattr(first_error.exception, "__notes__", [])
                )
            )
            self.assertIsInstance(second_error.exception.__cause__, ValueError)
            self.assertIsInstance(reset_error.exception.__cause__, ValueError)
            self.assertEqual(pipelines[0].update_frames, [0])
            self.assertEqual(pipelines[0].reset_count, 1)
            self.assertEqual(service.runtime_stats()["active_streams"], 0)

            self.assertEqual(
                service.update("camera_a", make_frame("camera_a", 2)),
                ["camera_a_session"],
            )

        self.assertEqual(len(pipelines), 2)
        self.assertEqual(pipelines[1].update_frames, [2])

    def test_quarantine_rejects_new_admission_without_appending_turn(self) -> None:
        lock_exit_started = threading.Event()
        release_lock_exit = threading.Event()

        class BlockingExitLock:
            def __init__(self) -> None:
                self._lock = threading.RLock()

            def __enter__(self) -> BlockingExitLock:
                self._lock.acquire()
                return self

            def __exit__(self, *_: object) -> None:
                lock_exit_started.set()
                if not release_lock_exit.wait(2.0):
                    raise TimeoutError("slot lock exit was not released")
                self._lock.release()

        class ResetFailingPipeline(FakePipeline):
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)
                self.fail_updates = False
                self.update_frames: list[int] = []

            def update(self, frame: FrameDetections) -> list[str]:
                self.update_frames.append(frame.frame_index)
                if self.fail_updates:
                    raise RuntimeError("existing stream update failed")
                self.frames_processed += 1
                return [frame.session_id]

            def reset(self) -> None:
                self.reset_count += 1
                raise ValueError("existing stream reset failed")

        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=ResetFailingPipeline,
            )
            self.assertIsNotNone(service)
            if service is None:
                return
            self.assertEqual(
                service.update("camera_a", make_frame("camera_a", 0)),
                ["camera_a_session"],
            )
            pipeline = pipelines[0]
            pipeline.fail_updates = True
            with service._condition:
                slot = service._slots["camera_a"]
                slot.lock = BlockingExitLock()

            with ThreadPoolExecutor(max_workers=3) as executor:
                failing = executor.submit(
                    service.update,
                    "camera_a",
                    make_frame("camera_a", 1),
                )
                try:
                    self.assertTrue(lock_exit_started.wait(1.0))
                    with service._condition:
                        quarantined_tail = slot.turn_tail
                    rejected_update = executor.submit(
                        service.update,
                        "camera_a",
                        make_frame("camera_a", 2),
                    )
                    rejected_reset = executor.submit(service.reset_stream, "camera_a")
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "pipeline is quarantined",
                    ) as update_error:
                        rejected_update.result(timeout=1.0)
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "pipeline is quarantined",
                    ) as reset_error:
                        rejected_reset.result(timeout=1.0)
                    self.assertIsInstance(update_error.exception.__cause__, ValueError)
                    self.assertIsInstance(reset_error.exception.__cause__, ValueError)
                    with service._condition:
                        self.assertEqual(service._active_operations, 1)
                        self.assertEqual(slot.in_flight, 1)
                        self.assertIs(slot.turn_tail, quarantined_tail)
                finally:
                    release_lock_exit.set()

                with self.assertRaisesRegex(
                    RuntimeError,
                    "existing stream update failed",
                ):
                    failing.result(timeout=2.0)

            self.assertEqual(pipeline.update_frames, [0, 1])
            self.assertEqual(pipeline.reset_count, 1)
            self.assertEqual(service.runtime_stats()["active_streams"], 0)
            self.assertEqual(
                service.update("camera_a", make_frame("camera_a", 3)),
                ["camera_a_session"],
            )

        self.assertEqual(len(pipelines), 2)
        self.assertEqual(pipelines[1].update_frames, [3])

    def test_first_input_rejection_keeps_stream_slot_for_retry(self) -> None:
        class FirstInputRejectingPipeline(FakePipeline):
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)
                self.update_frames: list[int] = []

            def update(self, frame: FrameDetections) -> list[str]:
                self.update_frames.append(frame.frame_index)
                if frame.frame_index == 0:
                    raise serving_api.FrameValidationError(
                        "invalid first frame",
                        code="frame_validation",
                    )
                self.frames_processed += 1
                return [frame.session_id]

        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=FirstInputRejectingPipeline,
            )
            self.assertIsNotNone(service)
            if service is None:
                return

            with self.assertRaises(serving_api.FrameValidationError):
                service.update("camera_a", make_frame("camera_a", 0))
            self.assertEqual(
                service.update("camera_a", make_frame("camera_a", 1)),
                ["camera_a_session"],
            )
            stats = service.runtime_stats()

        self.assertEqual(len(pipelines), 1)
        self.assertEqual(pipelines[0].update_frames, [0, 1])
        self.assertEqual(pipelines[0].reset_count, 0)
        self.assertEqual(stats["active_streams"], 1)
        self.assertEqual(stats["failed_stream_initializations"], 0)

    def test_frame_order_rejection_does_not_reset_existing_stream(self) -> None:
        class FrameOrderPipeline(FakePipeline):
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)
                self.last_frame_index: int | None = None

            def update(self, frame: FrameDetections) -> list[str]:
                if (
                    self.last_frame_index is not None
                    and frame.frame_index <= self.last_frame_index
                ):
                    raise serving_api.FrameOrderError(
                        "frame index did not increase",
                        code="frame_order",
                    )
                self.last_frame_index = frame.frame_index
                self.frames_processed += 1
                return [frame.session_id]

            def reset(self) -> None:
                self.last_frame_index = None
                super().reset()

        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                pipeline_registry=pipelines,
                pipeline_type=FrameOrderPipeline,
            )
            self.assertIsNotNone(service)
            if service is None:
                return

            self.assertEqual(
                service.update("camera_a", make_frame("camera_a", 1)),
                ["camera_a_session"],
            )
            with self.assertRaises(serving_api.FrameOrderError):
                service.update("camera_a", make_frame("camera_a", 0))
            self.assertEqual(pipelines[0].reset_count, 0)
            self.assertEqual(
                service.update("camera_a", make_frame("camera_a", 2)),
                ["camera_a_session"],
            )

        self.assertEqual(pipelines[0].reset_count, 0)
        self.assertEqual(pipelines[0].frames_processed, 2)

    def test_stream_failure_is_isolated_and_visible_in_service_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(Path(tmp), fail_stream="bad")
            self.assertIsNotNone(service)
            if service is None:
                return
            with self.assertRaisesRegex(RuntimeError, "bad"):
                service.update("bad", make_frame("bad"))
            result = service.update("good", make_frame("good"))
            stats = service.runtime_stats()

        self.assertEqual(result, ["good_session"])
        self.assertEqual(stats["failed_updates"], 1)
        self.assertEqual(stats["successful_updates"], 1)
        self.assertEqual(stats["per_stream"]["good"]["frames_processed"], 1)
        self.assertEqual(stats["model_runtime"]["model_load_count"], 1)

    def test_failed_first_frame_does_not_permanently_consume_stream_capacity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                max_streams=1,
                fail_stream="bad",
            )
            self.assertIsNotNone(service)
            if service is None:
                return
            with self.assertRaisesRegex(RuntimeError, "bad"):
                service.update("bad", make_frame("bad"))

            try:
                service.update("good", make_frame("good"))
            except getattr(serving_api, "StreamCapacityError") as exc:
                self.fail(f"failed first frame leaked stream capacity: {exc}")
            stats = service.runtime_stats()

        self.assertEqual(stats["stream_ids"], ["good"])
        self.assertEqual(stats["failed_stream_initializations"], 1)
        self.assertEqual(stats["capacity_rejections"], 0)

    def test_capacity_rejects_new_stream_until_idle_stream_is_evicted(self) -> None:
        clock_value = [0.0]
        pipelines: list[FakePipeline] = []
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                max_streams=1,
                idle_timeout_seconds=5.0,
                clock=lambda: clock_value[0],
                pipeline_registry=pipelines,
            )
            self.assertIsNotNone(service)
            if service is None:
                return
            service.update("camera_a", make_frame("camera_a"))
            capacity_error = getattr(serving_api, "StreamCapacityError")
            with self.assertRaises(capacity_error):
                service.update("camera_b", make_frame("camera_b"))
            clock_value[0] = 6.0
            result = service.update("camera_b", make_frame("camera_b"))
            stats = service.runtime_stats()

        self.assertEqual(result, ["camera_b_session"])
        self.assertEqual(stats["active_streams"], 1)
        self.assertEqual(stats["streams_evicted"], 1)
        self.assertEqual(stats["capacity_rejections"], 1)
        self.assertEqual(stats["stream_ids"], ["camera_b"])
        self.assertEqual(pipelines[0].reset_count, 1)

    def test_real_service_reuses_one_model_across_two_streams(self) -> None:
        service_type = getattr(serving_api, "MultiStreamPredictionService", None)
        config_type = getattr(serving_api, "MultiStreamServiceConfig", None)
        self.assertIsNotNone(service_type)
        self.assertIsNotNone(config_type)
        if service_type is None or config_type is None:
            return
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            write_tiny_checkpoint(checkpoint)
            service = service_type(
                config_type(
                    pipeline_config=PredictionPipelineConfig(
                        checkpoint_path=checkpoint,
                        device="cpu",
                        history_size=2,
                    ),
                    max_streams=2,
                )
            )
            service.update("camera_a", make_frame("camera_a"))
            service.update("camera_b", make_frame("camera_b"))
            stats = service.runtime_stats()

        service_runtime_id = stats["model_runtime"]["runtime_instance_id"]
        camera_a_runtime_id = stats["per_stream"]["camera_a"]["runtime_instance_id"]
        camera_b_runtime_id = stats["per_stream"]["camera_b"]["runtime_instance_id"]
        self.assertEqual(stats["active_streams"], 2)
        self.assertEqual(stats["model_runtime"]["model_load_count"], 1)
        self.assertEqual(stats["successful_updates"], 2)
        self.assertEqual(camera_a_runtime_id, service_runtime_id)
        self.assertEqual(camera_b_runtime_id, service_runtime_id)
        self.assertEqual(
            len({service_runtime_id, camera_a_runtime_id, camera_b_runtime_id}),
            1,
        )

    def test_predictions_include_stream_id_to_disambiguate_local_track_ids(self) -> None:
        service_type = serving_api.MultiStreamPredictionService
        config_type = serving_api.MultiStreamServiceConfig
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "fake.pt"
            runtime = FakeModelRuntime(checkpoint)

            class PredictionPipeline(FakePipeline):
                def update(self, frame: FrameDetections):
                    return [TrajectoryPrediction(track_id=1, future_points=[])]

            probe = PipelineConcurrencyProbe()

            def factory(config, *, model_runtime):
                return PredictionPipeline(
                    config,
                    model_runtime=model_runtime,
                    probe=probe,
                )

            service = service_type(
                config_type(
                    pipeline_config=PredictionPipelineConfig(
                        checkpoint_path=checkpoint,
                        device="cpu",
                    )
                ),
                model_runtime=runtime,
                pipeline_factory=factory,
            )

            prediction = service.update("front_camera", make_frame("front_camera"))[0]

        self.assertEqual(prediction.track_id, 1)
        self.assertEqual(prediction.metadata.get("stream_id"), "front_camera")


if __name__ == "__main__":
    unittest.main()
