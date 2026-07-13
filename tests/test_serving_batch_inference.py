from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data.structures import FrameDetections, TrackObservation
from src.prediction.models import PredictorOutput, build_motion_predictor
from src.serving.pipeline import MotionPredictionPipeline, PredictionPipelineConfig


def make_history(
    track_id: int,
    *,
    length: int = 3,
    center_x: float | None = None,
    center_y: float | None = None,
    angle: float = 0.0,
    last_quality: dict[str, float] | None = None,
) -> list[TrackObservation]:
    base_x = float(track_id * 10 if center_x is None else center_x)
    base_y = float(track_id if center_y is None else center_y)
    history = [
        TrackObservation(
            track_id=track_id,
            frame_index=index,
            frame_timestamp=float(index) * 0.1,
            center_x=base_x + index,
            center_y=base_y + index,
            velocity_x=1.0,
            velocity_y=0.5,
            width=20.0,
            height=10.0,
            angle=angle,
            confidence=0.9,
            class_id=1,
            class_name="car",
            bbox=[base_x + index - 10.0, 0.0, base_x + index + 10.0, 10.0],
            quality={
                "track_age": float(index + 1),
                "confidence": 0.9,
            },
        )
        for index in range(length)
    ]
    if history and last_quality:
        history[-1].quality.update(last_quality)
    return history


class FakeModelRuntime:
    def __init__(self, checkpoint_path: Path, *, agent_centric: bool = False) -> None:
        self.checkpoint_path = checkpoint_path.resolve()
        self.torch = torch
        self.device = torch.device("cpu")
        self.device_note = "unit-test-cpu"
        self.checkpoint_config = {
            "model": {
                "future_steps": 2,
                "spatial_channels": 6,
            },
            "data": {
                "agent_centric": agent_centric,
                "quality_feature_schema": "legacy_v1",
                "spatial_size": 8,
            },
        }
        self.model_cfg = dict(self.checkpoint_config["model"])
        self.data_cfg = dict(self.checkpoint_config["data"])
        self.model = object()
        self.runtime_instance_id = "batch-inference-test-runtime"
        self.call_shapes: list[dict[str, tuple[int, ...]]] = []

    def _record_shapes(
        self,
        *,
        history_states: torch.Tensor,
        spatial_tensor: torch.Tensor,
        quality_features: torch.Tensor,
        recent_error: torch.Tensor,
    ) -> None:
        self.call_shapes.append(
            {
                "history_states": tuple(history_states.shape),
                "spatial_tensor": tuple(spatial_tensor.shape),
                "quality_features": tuple(quality_features.shape),
                "recent_error": tuple(recent_error.shape),
            }
        )

    def forward(
        self,
        *,
        history_states: torch.Tensor,
        spatial_tensor: torch.Tensor,
        quality_features: torch.Tensor,
        recent_error: torch.Tensor,
    ) -> PredictorOutput:
        self._record_shapes(
            history_states=history_states,
            spatial_tensor=spatial_tensor,
            quality_features=quality_features,
            recent_error=recent_error,
        )
        marker = history_states[:, -1, 0]
        points = torch.stack(
            [
                torch.stack([marker, marker + 0.25], dim=-1),
                torch.stack([marker + 1.0, marker + 1.25], dim=-1),
            ],
            dim=1,
        )
        velocities = torch.stack(
            [
                torch.stack([marker + 2.0, marker + 2.25], dim=-1),
                torch.stack([marker + 3.0, marker + 3.25], dim=-1),
            ],
            dim=1,
        )
        uncertainty = torch.stack([marker / 100.0, marker / 100.0 + 0.1], dim=1)
        return PredictorOutput(
            future_points=points,
            future_velocities=velocities,
            fusion_weights={
                "temporal": marker / 100.0,
                "spatial": marker / 100.0 + 0.2,
                "quality": marker / 100.0 + 0.4,
            },
            uncertainty=uncertainty,
        )


class NonFiniteModelRuntime(FakeModelRuntime):
    def forward(self, **kwargs: torch.Tensor) -> PredictorOutput:
        output = super().forward(**kwargs)
        output.future_points[0, 0] = torch.tensor([float("nan"), float("inf")])
        output.future_points[0, 1, 0] = float("-inf")
        return output


class FailingModelRuntime(FakeModelRuntime):
    def forward(
        self,
        *,
        history_states: torch.Tensor,
        spatial_tensor: torch.Tensor,
        quality_features: torch.Tensor,
        recent_error: torch.Tensor,
    ) -> PredictorOutput:
        self._record_shapes(
            history_states=history_states,
            spatial_tensor=spatial_tensor,
            quality_features=quality_features,
            recent_error=recent_error,
        )
        raise RuntimeError("batch forward failed")


class TransferCountingTensor:
    def __init__(
        self,
        values: np.ndarray,
        *,
        name: str,
        cpu_calls: dict[str, int],
    ) -> None:
        self.values = np.asarray(values)
        self.name = name
        self.cpu_calls = cpu_calls

    def __getitem__(self, index: object) -> "TransferCountingTensor":
        return TransferCountingTensor(
            self.values[index],
            name=self.name,
            cpu_calls=self.cpu_calls,
        )

    def detach(self) -> "TransferCountingTensor":
        return self

    def float(self) -> "TransferCountingTensor":
        return self

    def cpu(self) -> "TransferCountingTensor":
        self.cpu_calls[self.name] = self.cpu_calls.get(self.name, 0) + 1
        return self

    def numpy(self) -> np.ndarray:
        return np.asarray(self.values, dtype=np.float32)

    def item(self) -> float:
        return float(np.asarray(self.values).item())


class TransferCountingRuntime(FakeModelRuntime):
    def __init__(self, checkpoint_path: Path) -> None:
        super().__init__(checkpoint_path)
        self.cpu_calls: dict[str, int] = {}

    def forward(self, **kwargs: torch.Tensor) -> PredictorOutput:
        output = super().forward(**kwargs)

        def wrapped(name: str, tensor: torch.Tensor) -> TransferCountingTensor:
            return TransferCountingTensor(
                tensor.detach().numpy(),
                name=name,
                cpu_calls=self.cpu_calls,
            )

        return PredictorOutput(
            future_points=wrapped("future_points", output.future_points),
            future_velocities=wrapped("future_velocities", output.future_velocities),
            fusion_weights={
                key: wrapped(f"fusion_weights.{key}", value)
                for key, value in output.fusion_weights.items()
            },
            uncertainty=wrapped("uncertainty", output.uncertainty),
        )


class StaticTrack:
    def __init__(self, history: list[TrackObservation]) -> None:
        self.history = history

    def recent_observations(self) -> list[TrackObservation]:
        return list(self.history)


class StaticTracker:
    def __init__(self, histories: list[list[TrackObservation]]) -> None:
        self._active = {
            history[-1].track_id: StaticTrack(history)
            for history in histories
        }
        self.reset_count = 0

    def update(self, frame: FrameDetections) -> None:
        del frame

    def active_tracks(self) -> dict[int, StaticTrack]:
        return dict(self._active)

    def reset(self) -> None:
        self.reset_count += 1


def make_pipeline(
    histories: list[list[TrackObservation]],
    *,
    runtime: FakeModelRuntime | None = None,
    agent_centric: bool = False,
    coordinate_frame: str = "pixel",
    max_mean_uncertainty: float = 0.0,
    max_velocity_delta_norm: float = 0.0,
) -> tuple[MotionPredictionPipeline, FakeModelRuntime]:
    checkpoint = Path("batch-inference-unused.pt")
    runtime = runtime or FakeModelRuntime(checkpoint, agent_centric=agent_centric)
    pipeline = MotionPredictionPipeline(
        PredictionPipelineConfig(
            checkpoint_path=checkpoint,
            device="cpu",
            history_size=3,
            min_track_age=1,
            coordinate_frame=coordinate_frame,
            homography_pixel_to_ground=(
                [2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0]
                if coordinate_frame == "ground_plane"
                else None
            ),
            max_mean_uncertainty=max_mean_uncertainty,
            max_velocity_delta_norm=max_velocity_delta_norm,
        ),
        model_runtime=runtime,
    )
    pipeline.tracker = StaticTracker(histories)
    return pipeline, runtime


def make_frame() -> FrameDetections:
    return FrameDetections(
        session_id="batch-test",
        frame_index=0,
        frame_timestamp=0.0,
        image_size=[320, 180],
        model_version="unit_test",
        detections=[],
    )


def write_tiny_checkpoint(path: Path, *, agent_centric: bool) -> None:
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
    with torch.random.fork_rng():
        torch.manual_seed(1729)
        model = build_motion_predictor(model_config)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "model": model_config,
                "data": {
                    "agent_centric": agent_centric,
                    "quality_feature_schema": "legacy_v1",
                    "spatial_size": 8,
                },
            },
        },
        path,
    )


def assert_predictions_equivalent(
    testcase: unittest.TestCase,
    batched: list,
    sequential: list,
) -> None:
    testcase.assertEqual(len(batched), len(sequential))
    for batched_item, sequential_item in zip(batched, sequential):
        testcase.assertEqual(batched_item.track_id, sequential_item.track_id)
        testcase.assertEqual(batched_item.coordinate_frame, sequential_item.coordinate_frame)
        testcase.assertEqual(batched_item.prediction_status, sequential_item.prediction_status)
        testcase.assertEqual(batched_item.metadata, sequential_item.metadata)
        testcase.assertEqual(
            set(batched_item.fusion_weights),
            set(sequential_item.fusion_weights),
        )
        np.testing.assert_allclose(
            batched_item.history_points,
            sequential_item.history_points,
            rtol=0.0,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            batched_item.future_points,
            sequential_item.future_points,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            batched_item.future_velocities,
            sequential_item.future_velocities,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            batched_item.uncertainty,
            sequential_item.uncertainty,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            [batched_item.fusion_weights[key] for key in sorted(batched_item.fusion_weights)],
            [sequential_item.fusion_weights[key] for key in sorted(sequential_item.fusion_weights)],
            rtol=1e-5,
            atol=1e-5,
        )
        testcase.assertEqual(
            set(batched_item.quality_diagnostics),
            set(sequential_item.quality_diagnostics),
        )
        np.testing.assert_allclose(
            [
                batched_item.quality_diagnostics[key]
                for key in sorted(batched_item.quality_diagnostics)
            ],
            [
                sequential_item.quality_diagnostics[key]
                for key in sorted(sequential_item.quality_diagnostics)
            ],
            rtol=1e-5,
            atol=1e-5,
        )


class MotionPredictionBatchInferenceTest(unittest.TestCase):
    def test_update_batches_three_predictable_tracks_into_one_forward(self) -> None:
        histories = [make_history(3), make_history(1), make_history(2)]
        pipeline, runtime = make_pipeline(histories)

        predictions = pipeline.update(make_frame())

        self.assertEqual([item.track_id for item in predictions], [3, 1, 2])
        self.assertEqual(len(runtime.call_shapes), 1)
        self.assertEqual(runtime.call_shapes[0]["history_states"], (3, 3, 10))
        self.assertEqual(runtime.call_shapes[0]["quality_features"], (3, 6))
        self.assertEqual(runtime.call_shapes[0]["spatial_tensor"], (3, 6, 8, 8))
        self.assertEqual(runtime.call_shapes[0]["recent_error"], (3, 4))
        for prediction, marker in zip(predictions, [32.0, 12.0, 22.0]):
            np.testing.assert_allclose(
                prediction.future_points,
                [[marker, marker + 0.25], [marker + 1.0, marker + 1.25]],
                rtol=0.0,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                prediction.future_velocities,
                [[marker + 2.0, marker + 2.25], [marker + 3.0, marker + 3.25]],
                rtol=0.0,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                prediction.uncertainty,
                [marker / 100.0, marker / 100.0 + 0.1],
                rtol=0.0,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                [prediction.fusion_weights[key] for key in ["temporal", "spatial", "quality"]],
                [marker / 100.0, marker / 100.0 + 0.2, marker / 100.0 + 0.4],
                rtol=0.0,
                atol=1e-6,
            )

    def test_mixed_predictable_and_no_predict_tracks_keep_active_order(self) -> None:
        histories = [make_history(3), make_history(1, length=2), make_history(2)]
        pipeline, runtime = make_pipeline(histories)

        predictions = pipeline.update(make_frame())

        self.assertEqual([item.track_id for item in predictions], [3, 1, 2])
        self.assertEqual(
            [item.prediction_status for item in predictions],
            ["ok", "history_too_short", "ok"],
        )
        self.assertEqual(predictions[1].future_points, [])
        self.assertEqual(len(runtime.call_shapes), 1)
        self.assertEqual(runtime.call_shapes[0]["history_states"][0], 2)

    def test_all_no_predict_reasons_skip_forward(self) -> None:
        histories = [
            make_history(7, length=2),
            make_history(4, last_quality={"track_age": 0.0}),
            make_history(5, last_quality={"bbox_area_ratio": 2.0}),
            make_history(6, last_quality={"velocity_delta_norm": 2.0}),
        ]
        pipeline, runtime = make_pipeline(histories, max_velocity_delta_norm=1.0)

        predictions = pipeline.update(make_frame())

        self.assertEqual([item.track_id for item in predictions], [7, 4, 5, 6])
        self.assertEqual(
            [item.prediction_status for item in predictions],
            ["history_too_short", "track_too_young", "large_bbox", "velocity_jump"],
        )
        self.assertTrue(all(item.future_points == [] for item in predictions))
        self.assertEqual(runtime.call_shapes, [])

    def test_each_batched_output_tensor_moves_to_cpu_once(self) -> None:
        histories = [make_history(3), make_history(1), make_history(2)]
        runtime = TransferCountingRuntime(Path("batch-inference-unused.pt"))
        pipeline, _ = make_pipeline(histories, runtime=runtime)

        pipeline.update(make_frame())

        self.assertEqual(
            runtime.cpu_calls,
            {
                "future_points": 1,
                "future_velocities": 1,
                "uncertainty": 1,
                "fusion_weights.temporal": 1,
                "fusion_weights.spatial": 1,
                "fusion_weights.quality": 1,
            },
        )

    def test_high_uncertainty_rejects_only_its_batch_item(self) -> None:
        histories = [make_history(1), make_history(3), make_history(2)]
        pipeline, runtime = make_pipeline(histories, max_mean_uncertainty=0.3)

        predictions = pipeline.update(make_frame())

        self.assertEqual(len(runtime.call_shapes), 1)
        self.assertEqual(
            [item.prediction_status for item in predictions],
            ["ok", "high_uncertainty", "ok"],
        )
        self.assertTrue(predictions[0].future_points)
        self.assertEqual(predictions[1].future_points, [])
        self.assertTrue(predictions[2].future_points)
        self.assertTrue(predictions[1].future_velocities)
        self.assertAlmostEqual(
            predictions[1].quality_diagnostics["mean_uncertainty"],
            0.37,
            places=6,
        )

    def test_agent_centric_pixel_decode_uses_each_tracks_own_reference(self) -> None:
        histories = [
            make_history(1, center_x=10.0, center_y=20.0, angle=0.0),
            make_history(2, center_x=100.0, center_y=40.0, angle=math.pi / 2.0),
        ]
        pipeline, runtime = make_pipeline(histories, agent_centric=True)

        predictions = pipeline.update(make_frame())

        self.assertEqual(runtime.call_shapes[0]["history_states"], (2, 3, 10))
        np.testing.assert_allclose(
            predictions[0].future_points,
            [[12.0, 22.25], [13.0, 23.25]],
            rtol=0.0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            predictions[1].future_points,
            [[101.75, 42.0], [100.75, 43.0]],
            rtol=0.0,
            atol=1e-5,
        )

    def test_agent_centric_ground_plane_decode_preserves_projection_order(self) -> None:
        history = make_history(1, center_x=10.0, center_y=20.0, angle=0.0)
        pipeline, _ = make_pipeline(
            [history],
            agent_centric=True,
            coordinate_frame="ground_plane",
        )

        prediction = pipeline.update(make_frame())[0]

        np.testing.assert_allclose(
            prediction.future_points,
            [[24.0, 66.75], [26.0, 69.75]],
            rtol=0.0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            prediction.history_points,
            [[20.0, 60.0], [22.0, 63.0], [24.0, 66.0]],
            rtol=0.0,
            atol=1e-6,
        )

    def test_non_finite_future_points_keep_existing_zero_fallback(self) -> None:
        histories = [make_history(1), make_history(2)]
        runtime = NonFiniteModelRuntime(Path("batch-inference-unused.pt"))
        pipeline, _ = make_pipeline(histories, runtime=runtime)

        predictions = pipeline.update(make_frame())

        self.assertEqual(predictions[0].future_points[0], [0.0, 0.0])
        self.assertEqual(predictions[0].future_points[1][0], 0.0)
        self.assertTrue(
            all(
                math.isfinite(value)
                for prediction in predictions
                for point in prediction.future_points
                for value in point
            )
        )

    def test_batch_forward_failure_resets_frame_without_partial_results(self) -> None:
        histories = [make_history(1), make_history(2)]
        runtime = FailingModelRuntime(Path("batch-inference-unused.pt"))
        pipeline, _ = make_pipeline(histories, runtime=runtime)

        with self.assertRaisesRegex(RuntimeError, "batch forward failed"):
            pipeline.update(make_frame())

        self.assertEqual(len(runtime.call_shapes), 1)
        self.assertEqual(runtime.call_shapes[0]["history_states"][0], 2)
        self.assertEqual(pipeline.tracker.reset_count, 1)
        stats = pipeline.runtime_stats()
        self.assertEqual(stats["processing_failures"], 1)
        self.assertEqual(stats["frames_processed"], 0)
        self.assertIsNone(stats["current_session_id"])

    def test_real_tiny_checkpoint_batch_matches_sequential_predictions(self) -> None:
        histories = [
            make_history(3, center_x=30.0, center_y=10.0, angle=0.2),
            make_history(1, center_x=5.0, center_y=2.0, angle=-0.4),
            make_history(2, center_x=17.0, center_y=8.0, angle=0.8),
        ]
        cases = [
            ("pixel", False),
            ("agent_centric", True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for coordinate_frame, agent_centric in cases:
                with self.subTest(coordinate_frame=coordinate_frame):
                    checkpoint = Path(tmp) / f"tiny_{coordinate_frame}.pt"
                    write_tiny_checkpoint(checkpoint, agent_centric=agent_centric)
                    pipeline = MotionPredictionPipeline(
                        PredictionPipelineConfig(
                            checkpoint_path=checkpoint,
                            device="cpu",
                            history_size=3,
                            min_track_age=1,
                            coordinate_frame=coordinate_frame,
                        )
                    )

                    batched = pipeline._predict_tracks(histories)
                    sequential = [pipeline._predict_track(history) for history in histories]

                    assert_predictions_equivalent(self, batched, sequential)


if __name__ == "__main__":
    unittest.main()
