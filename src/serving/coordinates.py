from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np


VALID_COORDINATE_FRAMES = {"pixel", "agent_centric", "ground_plane"}


def normalize_coordinate_frame(value: str | None) -> str:
    frame = (value or "pixel").strip().lower()
    if frame not in VALID_COORDINATE_FRAMES:
        known = ", ".join(sorted(VALID_COORDINATE_FRAMES))
        raise ValueError(f"coordinate_frame must be one of: {known}")
    return frame


@dataclass(slots=True)
class HomographyProjector:
    """Map image pixel points to a calibrated ground-plane coordinate system."""

    pixel_to_ground: np.ndarray
    calibration_id: str = "inline_unversioned"
    units: str = "unspecified"
    source: str = "inline_matrix"

    @classmethod
    def from_flat(cls, values: Sequence[float]) -> "HomographyProjector":
        if len(values) != 9:
            raise ValueError("homography must contain exactly 9 values")
        matrix = np.asarray([float(v) for v in values], dtype=np.float64).reshape(3, 3)
        if not np.isfinite(matrix).all():
            raise ValueError("homography matrix must contain only finite values")
        determinant = float(np.linalg.det(matrix))
        if not math.isfinite(determinant) or abs(determinant) < 1e-12:
            raise ValueError("homography matrix is singular")
        condition = float(np.linalg.cond(matrix))
        if not math.isfinite(condition) or condition > 1e12:
            raise ValueError("homography matrix condition number is too large")
        return cls(pixel_to_ground=matrix)

    @classmethod
    def from_config(cls, path: str | Path) -> "HomographyProjector":
        import yaml

        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        expected_keys = {
            "artifact_kind",
            "calibration_id",
            "known_points",
            "limitations",
            "pixel_to_ground",
            "schema_version",
            "source",
            "units",
            "validation_tolerance",
        }
        if (
            type(payload) is not dict
            or set(payload) != expected_keys
            or payload.get("artifact_kind") != "pixel_to_ground_homography_calibration"
            or payload.get("schema_version") != 1
            or type(payload.get("calibration_id")) is not str
            or not payload["calibration_id"]
            or payload.get("units") not in {"meter", "centimeter"}
            or type(payload.get("source")) is not str
            or not payload["source"]
            or type(payload.get("limitations")) is not list
        ):
            raise ValueError("homography calibration config schema mismatch")
        projector = cls.from_flat(payload["pixel_to_ground"])
        projector.calibration_id = payload["calibration_id"]
        projector.units = payload["units"]
        projector.source = payload["source"]
        tolerance = float(payload["validation_tolerance"])
        known = payload["known_points"]
        if not math.isfinite(tolerance) or tolerance <= 0 or type(known) is not list or len(known) < 4:
            raise ValueError("homography calibration validation contract mismatch")
        for index, item in enumerate(known):
            if type(item) is not dict or set(item) != {"ground", "pixel"}:
                raise ValueError(f"homography known point {index} schema mismatch")
            actual = projector.project_points([item["pixel"]])[0]
            expected = [float(value) for value in item["ground"][:2]]
            if len(expected) != 2 or not np.allclose(actual, expected, rtol=0.0, atol=tolerance):
                raise ValueError(f"homography known point {index} does not match calibration")
            restored = projector.unproject_points([expected])[0]
            pixel = [float(value) for value in item["pixel"][:2]]
            if len(pixel) != 2 or not np.allclose(restored, pixel, rtol=0.0, atol=tolerance):
                raise ValueError(f"homography known point {index} is not reversible")
        return projector

    def project_points(self, points: Iterable[Iterable[float]]) -> List[List[float]]:
        return self._transform(points, self.pixel_to_ground, direction="pixel-to-ground")

    def unproject_points(self, points: Iterable[Iterable[float]]) -> List[List[float]]:
        return self._transform(
            points, np.linalg.inv(self.pixel_to_ground), direction="ground-to-pixel"
        )

    @staticmethod
    def _transform(
        points: Iterable[Iterable[float]], matrix: np.ndarray, *, direction: str
    ) -> List[List[float]]:
        rows = []
        for point in points:
            values = list(point)
            if len(values) < 2:
                raise ValueError(f"{direction} point must contain x and y")
            x, y = [float(v) for v in values[:2]]
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError(f"{direction} point must be finite")
            vec = matrix @ np.asarray([x, y, 1.0], dtype=np.float64)
            scale = float(vec[2])
            if not math.isfinite(scale) or abs(scale) < 1e-12:
                raise ValueError(f"{direction} point lies on the homography horizon (invalid scale)")
            result = [float(vec[0] / scale), float(vec[1] / scale)]
            if not all(math.isfinite(value) for value in result):
                raise ValueError(f"{direction} produced a non-finite point")
            rows.append(result)
        return rows


def build_homography_projector(
    *,
    flat_values: Sequence[float] | None,
    config_path: str | Path | None,
) -> HomographyProjector | None:
    if flat_values is not None and config_path is not None:
        raise ValueError("provide only one homography source: inline values or versioned config")
    if config_path is not None:
        return HomographyProjector.from_config(config_path)
    if flat_values is not None:
        return HomographyProjector.from_flat(flat_values)
    return None
