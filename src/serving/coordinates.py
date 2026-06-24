from __future__ import annotations

from dataclasses import dataclass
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

    @classmethod
    def from_flat(cls, values: Sequence[float]) -> "HomographyProjector":
        if len(values) != 9:
            raise ValueError("homography must contain exactly 9 values")
        matrix = np.asarray([float(v) for v in values], dtype=np.float64).reshape(3, 3)
        if abs(float(np.linalg.det(matrix))) < 1e-12:
            raise ValueError("homography matrix is singular")
        return cls(pixel_to_ground=matrix)

    def project_points(self, points: Iterable[Iterable[float]]) -> List[List[float]]:
        rows = []
        for point in points:
            x, y = [float(v) for v in list(point)[:2]]
            vec = self.pixel_to_ground @ np.asarray([x, y, 1.0], dtype=np.float64)
            scale = float(vec[2])
            if abs(scale) < 1e-12:
                rows.append([0.0, 0.0])
            else:
                rows.append([float(vec[0] / scale), float(vec[1] / scale)])
        return rows
