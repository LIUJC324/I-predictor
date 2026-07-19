from __future__ import annotations

from dataclasses import dataclass
from typing import Any


LEGACY_ZERO_CONTEXT_V1 = "legacy_zero_context_v1"


@dataclass(frozen=True, slots=True)
class FeatureBatch:
    spatial_tensor: Any
    recent_error: Any
    disclosure: dict[str, str]


class LegacyZeroFeatureBuilder:
    contract_id = LEGACY_ZERO_CONTEXT_V1

    @property
    def disclosure(self) -> dict[str, str]:
        return {
            "feature_contract": self.contract_id,
            "spatial_context_status": "legacy_zero_unavailable",
            "recent_error_status": "legacy_zero_unavailable",
        }

    def build(
        self,
        *,
        batch_size: int,
        spatial_channels: int,
        spatial_size: int,
        torch_module: Any,
        device: Any,
    ) -> FeatureBatch:
        if batch_size < 1 or spatial_channels < 1 or spatial_size < 1:
            raise ValueError("feature batch dimensions must be positive")
        return FeatureBatch(
            spatial_tensor=torch_module.zeros(
                (batch_size, spatial_channels, spatial_size, spatial_size),
                dtype=torch_module.float32,
                device=device,
            ),
            recent_error=torch_module.zeros(
                (batch_size, 4), dtype=torch_module.float32, device=device
            ),
            disclosure=self.disclosure,
        )


def build_feature_builder(contract: str) -> LegacyZeroFeatureBuilder:
    normalized = str(contract).strip().lower()
    if normalized == LEGACY_ZERO_CONTEXT_V1:
        return LegacyZeroFeatureBuilder()
    raise ValueError(f"unknown serving feature contract: {contract!r}")
