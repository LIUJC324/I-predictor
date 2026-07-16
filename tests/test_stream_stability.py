from __future__ import annotations

import unittest
from pathlib import Path

from scripts.run_stream_stability_test import evaluate_stability, resolve_output_paths


class StreamStabilityTest(unittest.TestCase):
    def test_formal_outputs_are_scoped_to_one_run(self) -> None:
        root = Path("formal-root")
        output_json, output_md = resolve_output_paths(
            run_id="release-001",
            output_root=root,
            output_json=None,
            output_md=None,
            default_dir=Path("legacy"),
        )
        expected = (root / "release-001" / "stream_stability").resolve()
        self.assertEqual(output_json, expected / "stream_stability_report.json")
        self.assertEqual(output_md, expected / "stream_stability_report.md")

    def test_accepts_bounded_memory_and_complete_processing(self) -> None:
        metrics = {
            "expected_frames": 1000,
            "frames_processed": 1000,
            "frames_rejected": 0,
            "processing_failures": 0,
            "session_resets": 4,
            "expected_session_resets": 4,
            "processing_fps": 30.0,
            "rss_peak_growth_mb": 24.0,
            "gpu_peak_growth_mb": 16.0,
            "max_active_tracks": 20,
        }
        gates = {
            "min_processing_fps": 10.0,
            "max_rss_growth_mb": 64.0,
            "max_gpu_growth_mb": 64.0,
            "max_active_tracks": 100,
        }

        result = evaluate_stability(metrics, gates)

        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["failures"], [])

    def test_rejects_incomplete_processing_growth_and_state_leaks(self) -> None:
        metrics = {
            "expected_frames": 1000,
            "frames_processed": 999,
            "frames_rejected": 1,
            "processing_failures": 2,
            "session_resets": 3,
            "expected_session_resets": 4,
            "processing_fps": 5.0,
            "rss_peak_growth_mb": 96.0,
            "gpu_peak_growth_mb": 80.0,
            "max_active_tracks": 120,
        }
        gates = {
            "min_processing_fps": 10.0,
            "max_rss_growth_mb": 64.0,
            "max_gpu_growth_mb": 64.0,
            "max_active_tracks": 100,
        }

        result = evaluate_stability(metrics, gates)

        self.assertEqual(result["status"], "fail")
        for signal in (
            "frames_processed",
            "frames_rejected",
            "processing_failures",
            "session_resets",
            "processing_fps",
            "rss_peak_growth_mb",
            "gpu_peak_growth_mb",
            "max_active_tracks",
        ):
            self.assertTrue(any(signal in item for item in result["failures"]), signal)

    def test_rejects_unexpected_checkpoint_fallback(self) -> None:
        metrics = {
            "expected_frames": 10,
            "frames_processed": 10,
            "frames_rejected": 0,
            "processing_failures": 0,
            "session_resets": 1,
            "expected_session_resets": 1,
            "processing_fps": 30.0,
            "rss_peak_growth_mb": 1.0,
            "gpu_peak_growth_mb": 1.0,
            "max_active_tracks": 2,
            "checkpoint_resolution": {
                "mode": "registry_profile",
                "profile_id": "bytetrack_public_v2",
                "checkpoint_id": "target_domain_v1_20260624",
                "fallback_used": True,
            },
        }
        gates = {
            "min_processing_fps": 10.0,
            "max_rss_growth_mb": 64.0,
            "max_gpu_growth_mb": 64.0,
            "max_active_tracks": 100,
            "expected_checkpoint_profile": "bytetrack_public_v2",
            "expected_checkpoint_id": "public_v2_bytetrack_20260710",
            "allow_checkpoint_fallback": False,
        }

        result = evaluate_stability(metrics, gates)

        self.assertEqual(result["status"], "fail")
        self.assertTrue(any("checkpoint_id" in item for item in result["failures"]))
        self.assertTrue(any("fallback" in item for item in result["failures"]))


if __name__ == "__main__":
    unittest.main()
