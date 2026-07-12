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
    ) -> None:
        self.config = config
        self.model_runtime = model_runtime
        self.probe = probe
        self.fail_stream = fail_stream
        self.stream_id = str(config.metadata["stream_id"])
        self.frames_processed = 0
        self.failures = 0
        self.reset_count = 0

    def update(self, frame: FrameDetections) -> list[str]:
        self.probe.enter()
        try:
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
            return FakePipeline(
                config,
                model_runtime=model_runtime,
                probe=probe,
                fail_stream=fail_stream,
            )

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

    def test_same_stream_is_serialized_while_different_streams_can_overlap(self) -> None:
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

            probe.max_active = 0
            with ThreadPoolExecutor(max_workers=2) as executor:
                different_streams = [
                    executor.submit(service.update, stream_id, make_frame(stream_id, 0))
                    for stream_id in ("camera_b", "camera_c")
                ]
                [future.result() for future in different_streams]

        self.assertEqual(probe.max_active, 2)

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
        with tempfile.TemporaryDirectory() as tmp:
            service, _ = self._build_fake_service(
                Path(tmp),
                max_streams=1,
                idle_timeout_seconds=5.0,
                clock=lambda: clock_value[0],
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
