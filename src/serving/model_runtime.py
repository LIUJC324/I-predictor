from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any

from src.prediction.models import build_motion_predictor


class PredictionModelRuntime:
    """Own one loaded prediction model and serialize shared forward calls."""

    def __init__(self, *, checkpoint_path: str | Path, device: str = "auto") -> None:
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self._model_load_count = 0
        self.torch = __import__("torch")
        self.device, self.device_note = self.resolve_device(self.torch, device)
        checkpoint = self.torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError(
                f"checkpoint must be a mapping with model_state_dict: {self.checkpoint_path}"
            )
        self.checkpoint_config = dict(checkpoint.get("config") or {})
        self.model_cfg = dict(self.checkpoint_config.get("model") or {})
        self.data_cfg = dict(self.checkpoint_config.get("data") or {})
        self.model = build_motion_predictor(self.model_cfg).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.runtime_instance_id = uuid.uuid4().hex
        self._model_load_count += 1
        self._inference_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._inference_calls = 0
        self._inference_failures = 0

    def forward(
        self,
        *,
        history_states: Any,
        spatial_tensor: Any,
        quality_features: Any,
        recent_error: Any,
    ) -> Any:
        with self._inference_lock:
            try:
                with self.torch.no_grad():
                    output = self.model(
                        history_states=history_states,
                        spatial_tensor=spatial_tensor,
                        quality_features=quality_features,
                        recent_error=recent_error,
                    )
            except Exception:
                with self._stats_lock:
                    self._inference_failures += 1
                raise
            with self._stats_lock:
                self._inference_calls += 1
            return output

    def snapshot(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "checkpoint_path": str(self.checkpoint_path),
                "device": str(self.device),
                "device_note": self.device_note,
                "runtime_instance_id": self.runtime_instance_id,
                "model_load_count": self._model_load_count,
                "inference_calls": self._inference_calls,
                "inference_failures": self._inference_failures,
            }

    @staticmethod
    def resolve_device(torch_module: Any, requested: str) -> tuple[Any, str]:
        normalized = str(requested).lower()
        if normalized == "auto":
            if torch_module.cuda.is_available():
                return torch_module.device("cuda:0"), "auto->cuda:0"
            return torch_module.device("cpu"), "auto->cpu"
        if normalized.startswith("cuda"):
            if torch_module.cuda.is_available():
                return torch_module.device(requested), f"manual->{requested}"
            return torch_module.device("cpu"), f"manual->{requested} (fallback cpu)"
        return torch_module.device("cpu"), f"manual->{requested}"
