from __future__ import annotations

import unittest

import torch


class ServingFeatureContractTests(unittest.TestCase):
    def test_legacy_zero_builder_is_explicit_deterministic_and_shaped(self) -> None:
        from src.serving.features import build_feature_builder

        builder = build_feature_builder("legacy_zero_context_v1")
        batch = builder.build(
            batch_size=3,
            spatial_channels=6,
            spatial_size=8,
            torch_module=torch,
            device=torch.device("cpu"),
        )
        self.assertEqual(tuple(batch.spatial_tensor.shape), (3, 6, 8, 8))
        self.assertEqual(tuple(batch.recent_error.shape), (3, 4))
        self.assertEqual(int(torch.count_nonzero(batch.spatial_tensor)), 0)
        self.assertEqual(int(torch.count_nonzero(batch.recent_error)), 0)
        self.assertEqual(
            batch.disclosure,
            {
                "feature_contract": "legacy_zero_context_v1",
                "spatial_context_status": "legacy_zero_unavailable",
                "recent_error_status": "legacy_zero_unavailable",
            },
        )

    def test_unknown_feature_contract_fails_closed(self) -> None:
        from src.serving.features import build_feature_builder

        with self.assertRaisesRegex(ValueError, "feature contract"):
            build_feature_builder("pretend_real_context")

    def test_pipeline_discloses_legacy_contract_on_every_prediction(self) -> None:
        from tests.test_serving_batch_inference import make_frame, make_history, make_pipeline

        pipeline, _ = make_pipeline([make_history(1)])
        prediction = pipeline.update(make_frame())[0]
        self.assertEqual(prediction.metadata["feature_contract"], "legacy_zero_context_v1")
        self.assertEqual(
            prediction.metadata["spatial_context_status"], "legacy_zero_unavailable"
        )
        self.assertEqual(
            prediction.metadata["recent_error_status"], "legacy_zero_unavailable"
        )
        self.assertEqual(
            pipeline.runtime_stats()["feature_contract"], "legacy_zero_context_v1"
        )
