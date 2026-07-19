from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class HomographyCalibrationTests(unittest.TestCase):
    def test_versioned_synthetic_calibration_maps_known_points_and_roundtrips(self) -> None:
        from src.serving.coordinates import HomographyProjector

        projector = HomographyProjector.from_config(
            PROJECT_ROOT / "configs/examples/homography_synthetic_demo.yaml"
        )
        self.assertEqual(projector.calibration_id, "synthetic_pixel_to_ground_demo_v1")
        self.assertEqual(projector.units, "meter")
        ground = projector.project_points([[640.0, 360.0], [740.0, 460.0]])
        np.testing.assert_allclose(ground, [[0.0, 0.0], [5.0, 5.0]], atol=1e-9)
        np.testing.assert_allclose(
            projector.unproject_points(ground),
            [[640.0, 360.0], [740.0, 460.0]],
            atol=1e-9,
        )

    def test_nonfinite_singular_ill_conditioned_and_horizon_points_fail(self) -> None:
        from src.serving.coordinates import HomographyProjector

        for values in (
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, math.nan],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [1e-14, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ):
            with self.subTest(values=values), self.assertRaisesRegex(
                ValueError, "finite|singular|condition"
            ):
                HomographyProjector.from_flat(values)
        projector = HomographyProjector.from_flat(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0]
        )
        with self.assertRaisesRegex(ValueError, "horizon|scale"):
            projector.project_points([[1.0, 2.0]])

    def test_projector_source_is_mutually_exclusive(self) -> None:
        from src.serving.coordinates import build_homography_projector

        config = PROJECT_ROOT / "configs/examples/homography_synthetic_demo.yaml"
        with self.assertRaisesRegex(ValueError, "one homography"):
            build_homography_projector(
                flat_values=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                config_path=config,
            )
        projector = build_homography_projector(flat_values=None, config_path=config)
        self.assertEqual(projector.calibration_id, "synthetic_pixel_to_ground_demo_v1")
